//! P1 M1 behavior tests: x64 guests at identity addresses. Each test uses its own guest address
//! range, since tests run concurrently in one process.

use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::Arc;
use umi::{reg, Access, Engine, Exit, Fault, Prot, Vcpu};

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    code: u64,
    stack_top: u64,
    /// Final addresses of the labels `f` returned.
    labels: Vec<u64>,
}

/// Map 64 KiB of code (RX), 64 KiB of data (RW) and a 64 KiB stack (RW) at `base`, assemble `f`
/// into the code, and point RIP/RSP at it.
fn guest(base: u64, f: impl FnOnce(&mut CodeAssembler, u64)) -> Guest {
    guest_l(base, |a, d| {
        f(a, d);
        vec![]
    })
}

fn guest_l(base: u64, f: impl FnOnce(&mut CodeAssembler, u64) -> Vec<CodeLabel>) -> Guest {
    let engine = Engine::new().expect("engine");
    let code = base;
    let data = base + 0x1_0000;
    let stack = base + 0x2_0000;
    engine.map(code, 0x1_0000, Prot::RX).unwrap();
    engine.map(data, 0x1_0000, Prot::RW).unwrap();
    engine.map(stack, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    let ls = f(&mut a, data);
    let res = a.assemble_options(code, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(code, &res.inner.code_buffer).unwrap();
    let labels = ls.iter().map(|l| res.label_ip(l).unwrap()).collect();
    let mut cpu = Vcpu::new(&engine).unwrap();
    let stack_top = stack + 0x1_0000 - 0x100;
    cpu.state_mut().rip = code;
    cpu.state_mut().gpr[reg::RSP] = stack_top;
    Guest { engine, cpu, code, stack_top, labels }
}

fn expect_syscall(g: &mut Guest) -> u64 {
    match g.cpu.run() {
        Exit::Syscall { pc, next } => {
            assert_eq!(g.cpu.state().rip, next);
            pc
        }
        e => panic!("expected syscall, got {e:?}"),
    }
}

#[test]
fn syscall_exit_and_resume() {
    let mut g = guest(0x0100_0000, |a, _| {
        a.mov(eax, 42).unwrap();
        a.syscall().unwrap();
        a.add(rax, 1).unwrap();
        a.syscall().unwrap();
    });
    let pc = expect_syscall(&mut g);
    assert_eq!(pc, g.code + 5);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 42);
    assert_eq!(g.cpu.state().gpr[reg::RCX], pc + 2, "syscall writes rcx = next");
    expect_syscall(&mut g);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 43);
}

#[test]
fn loop_with_linking() {
    let mut g = guest(0x0110_0000, |a, _| {
        let mut top = a.create_label();
        a.xor(eax, eax).unwrap();
        a.mov(ecx, 100_000).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(rax, rcx).unwrap();
        a.dec(ecx).unwrap();
        a.jnz(top).unwrap();
        a.syscall().unwrap();
    });
    expect_syscall(&mut g);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 100_000u64 * 100_001 / 2);
    let s = g.cpu.stats;
    assert!(s.links_patched >= 2, "{s:?}");
    assert!(s.dispatcher_entries < 10, "linked loop must not bounce through the dispatcher: {s:?}");
}

#[test]
fn call_ret_pushes_guest_return_address() {
    let mut ret_site = 0;
    let mut g = guest(0x0120_0000, |a, _| {
        let mut f = a.create_label();
        let mut after = a.create_label();
        a.xor(eax, eax).unwrap();
        a.mov(ecx, 1000).unwrap();
        let mut top = a.create_label();
        a.set_label(&mut top).unwrap();
        a.call(f).unwrap();
        a.set_label(&mut after).unwrap();
        a.dec(ecx).unwrap();
        a.jnz(top).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut f).unwrap();
        a.mov(rbx, qword_ptr(rsp)).unwrap(); // the return address the guest sees
        a.add(rax, 1).unwrap();
        a.ret().unwrap();
        let _ = &mut ret_site;
    });
    expect_syscall(&mut g);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1000);
    // `call f` is at code+7 (xor 2 + mov 5), 5 bytes long.
    assert_eq!(g.cpu.state().gpr[reg::RBX], g.code + 12, "stack must hold the guest return PC");
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top);
    assert!(g.cpu.stats.ibl_misses <= 2, "{:?}", g.cpu.stats);
}

#[test]
fn ret_imm_and_nested_calls() {
    let mut g = guest(0x0130_0000, |a, _| {
        let mut f = a.create_label();
        let mut h = a.create_label();
        a.push(1).unwrap();
        a.push(2).unwrap();
        a.call(f).unwrap(); // f returns with ret 16, popping both
        a.syscall().unwrap();
        a.set_label(&mut f).unwrap();
        a.call(h).unwrap();
        a.add(rax, 10).unwrap();
        a.ret_1(16).unwrap();
        a.set_label(&mut h).unwrap();
        a.mov(eax, 5).unwrap();
        a.ret().unwrap();
    });
    expect_syscall(&mut g);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 15);
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top);
}

#[test]
fn indirect_jump_table_and_calls() {
    let mut g = guest_l(0x0140_0000, |a, data| {
        let mut t: Vec<CodeLabel> = (0..4).map(|_| a.create_label()).collect();
        let mut next = a.create_label();
        let mut done = a.create_label();
        let mut f = a.create_label();
        a.xor(eax, eax).unwrap();
        a.mov(r8d, 1000).unwrap();
        a.set_label(&mut next).unwrap();
        a.sub(r8, 1).unwrap();
        a.js(done).unwrap();
        a.mov(rdx, r8).unwrap();
        a.and(edx, 3).unwrap();
        a.mov(r9, data + 0x100).unwrap(); // jump table, filled in below
        a.jmp(qword_ptr(r9 + rdx * 8)).unwrap(); // indirect jmp through memory
        for (k, l) in t.iter_mut().enumerate() {
            a.set_label(l).unwrap();
            a.add(rax, k as i32 + 1).unwrap();
            a.jmp(next).unwrap();
        }
        a.set_label(&mut done).unwrap();
        // Indirect calls: through a register and through memory.
        a.lea(r10, qword_ptr(f)).unwrap();
        a.call(r10).unwrap();
        a.mov(qword_ptr(data), r10).unwrap();
        a.mov(r11, data).unwrap();
        a.call(qword_ptr(r11)).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut f).unwrap();
        a.add(rax, 1000).unwrap();
        a.ret().unwrap();
        t
    });
    let table: Vec<u8> = g.labels.iter().flat_map(|l| l.to_le_bytes()).collect();
    g.engine.write(g.code + 0x1_0100, &table).unwrap();
    expect_syscall(&mut g);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 250 * (1 + 2 + 3 + 4) + 2000);
}

#[test]
fn flags_survive_rewritten_control_flow() {
    let mut g = guest(0x0150_0000, |a, _| {
        let mut f = a.create_label();
        let mut j = a.create_label();
        a.xor(eax, eax).unwrap();
        a.stc().unwrap();
        a.call(f).unwrap(); // CF must survive call + ret (IBL)
        a.adc(rax, 0).unwrap(); // rax = 1
        a.stc().unwrap();
        a.lea(rdx, qword_ptr(j)).unwrap();
        a.jmp(rdx).unwrap(); // CF must survive an indirect jump (miss, then hit next time)
        a.set_label(&mut j).unwrap();
        a.adc(rax, 0).unwrap(); // rax = 2
        a.std().unwrap();
        a.syscall().unwrap();
        a.set_label(&mut f).unwrap();
        a.ret().unwrap();
    });
    expect_syscall(&mut g);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 2);
    assert_ne!(g.cpu.state().rflags & 0x400, 0, "DF set by the guest must be visible");
}

#[test]
fn load_fault_is_precise_and_retryable() {
    let mut g = guest(0x0160_0000, |a, _| {
        a.mov(rbx, 0x1234u64).unwrap();
        a.mov(rax, qword_ptr(rsi)).unwrap(); // rsi -> unmapped page
        a.add(rax, rbx).unwrap();
        a.syscall().unwrap();
    });
    let unmapped = 0x0168_0000u64;
    g.cpu.state_mut().gpr[reg::RSI] = unmapped;
    g.cpu.state_mut().gpr[reg::R12] = 0x77;
    match g.cpu.run() {
        Exit::Fault { pc, fault: Fault::Access { addr, access: Access::Read } } => {
            assert_eq!(pc, g.code + 10);
            assert_eq!(addr, unmapped);
        }
        e => panic!("{e:?}"),
    }
    assert_eq!(g.cpu.state().rip, g.code + 10);
    assert_eq!(g.cpu.state().gpr[reg::RBX], 0x1234);
    assert_eq!(g.cpu.state().gpr[reg::R12], 0x77);
    g.engine.map(unmapped, 0x1000, Prot::RW).unwrap();
    g.engine.write(unmapped, &5u64.to_le_bytes()).unwrap();
    expect_syscall(&mut g);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0x1234 + 5);
}

/// Make the page below RSP fault when a translated call pushes its return address.
#[cfg(windows)]
fn fault_stack_page(addr: u64) {
    use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_READWRITE, VirtualProtect};
    let mut old = 0;
    assert_ne!(
        unsafe { VirtualProtect(addr as *const _, 0x1000, PAGE_READWRITE | PAGE_GUARD, &mut old) },
        0
    );
}

#[cfg(target_os = "linux")]
fn fault_stack_page(addr: u64) {
    assert_eq!(unsafe { libc::mprotect(addr as *mut _, 0x1000, libc::PROT_NONE) }, 0);
}

#[cfg(windows)]
fn restore_stack_page(_addr: u64) {}

#[cfg(target_os = "linux")]
fn restore_stack_page(addr: u64) {
    assert_eq!(
        unsafe { libc::mprotect(addr as *mut _, 0x1000, libc::PROT_READ | libc::PROT_WRITE) },
        0
    );
}

#[cfg(windows)]
fn no_access_page(addr: u64) {
    use windows_sys::Win32::System::Memory::{PAGE_NOACCESS, VirtualProtect};
    let mut old = 0;
    assert_ne!(unsafe { VirtualProtect(addr as *const _, 0x1000, PAGE_NOACCESS, &mut old) }, 0);
}

#[cfg(target_os = "linux")]
fn no_access_page(addr: u64) {
    assert_eq!(unsafe { libc::mprotect(addr as *mut _, 0x1000, libc::PROT_NONE) }, 0);
}

#[test]
fn faulting_call_push_leaves_state_before_call() {
    let mut g = guest(0x0170_0000, |a, _| {
        let mut f = a.create_label();
        let mut f2 = a.create_label();
        a.call(f).unwrap(); // direct call: the push faults
        a.lea(rdx, qword_ptr(f2)).unwrap();
        a.call(rdx).unwrap(); // indirect call: the push faults with the target in a scratch reg
        a.syscall().unwrap();
        a.set_label(&mut f).unwrap();
        a.ret().unwrap();
        a.set_label(&mut f2).unwrap();
        a.ret().unwrap();
    });
    let stack = g.code + 0x2_0000;
    // RSP at the bottom of the second stack page; writes to the first page fault.
    let stack_ptr = stack + 0x2000;
    fault_stack_page(stack + 0x1000);
    g.cpu.state_mut().gpr[reg::RSP] = stack_ptr;
    g.cpu.state_mut().gpr[reg::RDX] = 0xD0D0;
    match g.cpu.run() {
        Exit::Fault { pc, fault: Fault::Access { .. } } => assert_eq!(pc, g.code),
        e => panic!("{e:?}"),
    }
    assert_eq!(g.cpu.state().gpr[reg::RSP], stack_ptr, "stack_ptr unchanged by the faulting call");
    assert_eq!(g.cpu.state().gpr[reg::RDX], 0xD0D0);
    // Keep the page faulting, skip the direct call, and fault the indirect one.
    fault_stack_page(stack + 0x1000);
    g.cpu.state_mut().rip = g.code + 5;
    match g.cpu.run() {
        Exit::Fault { pc, .. } => assert_eq!(pc, g.code + 12),
        e => panic!("{e:?}"),
    }
    assert_eq!(g.cpu.state().gpr[reg::RSP], stack_ptr);
    assert_eq!(g.cpu.state().gpr[reg::RDX], g.code + 17, "rdx keeps the guest value (lea result), not the scratch copy");
    // Make the stack writable: retrying the call succeeds.
    restore_stack_page(stack + 0x1000);
    expect_syscall(&mut g);
    assert_eq!(g.cpu.state().gpr[reg::RSP], stack_ptr);
}

#[test]
fn faulting_ret_pop() {
    let mut g = guest(0x0180_0000, |a, _| {
        a.ret().unwrap();
    });
    // RSP at the start of a no-access page with a usable page below it for the exception frame.
    let page = g.code + 0x2_8000;
    g.engine.protect(g.code + 0x2_0000, Prot::RW).unwrap();
    no_access_page(page);
    g.cpu.state_mut().gpr[reg::RSP] = page;
    g.cpu.state_mut().gpr[reg::RAX] = 1;
    g.cpu.state_mut().gpr[reg::RCX] = 2;
    g.cpu.state_mut().gpr[reg::RDX] = 3;
    match g.cpu.run() {
        Exit::Fault { pc, fault: Fault::Access { addr, access: Access::Read } } => {
            assert_eq!(pc, g.code);
            assert_eq!(addr, page);
        }
        e => panic!("{e:?}"),
    }
    let s = g.cpu.state();
    assert_eq!((s.gpr[reg::RAX], s.gpr[reg::RCX], s.gpr[reg::RDX], s.gpr[reg::RSP]), (1, 2, 3, page));
}

#[test]
fn traps_and_invalid_opcodes() {
    let mut g = guest(0x0190_0000, |a, _| {
        a.int3().unwrap();
        a.int(0x2e).unwrap();
        a.ud2().unwrap();
    });
    assert_eq!(g.cpu.run(), Exit::Interrupt { vector: 3, pc: g.code, next: g.code + 1 });
    assert_eq!(g.cpu.state().rip, g.code + 1);
    assert_eq!(g.cpu.run(), Exit::Interrupt { vector: 0x2e, pc: g.code + 1, next: g.code + 3 });
    assert_eq!(g.cpu.run(), Exit::Fault { pc: g.code + 3, fault: Fault::InvalidOpcode });
    assert_eq!(g.cpu.state().rip, g.code + 3, "faults leave rip at the instruction");
}

#[test]
fn divide_error() {
    let mut g = guest(0x01A0_0000, |a, _| {
        a.xor(ecx, ecx).unwrap();
        a.div(rcx).unwrap();
    });
    assert_eq!(g.cpu.run(), Exit::Fault { pc: g.code + 2, fault: Fault::DivideError });
}

#[test]
fn no_execute_from_data() {
    let mut g = guest(0x01B0_0000, |a, data| {
        a.mov(rax, data).unwrap();
        a.jmp(rax).unwrap();
    });
    let data = g.code + 0x1_0000;
    g.engine.write(data, &[0x90, 0x0F, 0x05]).unwrap();
    assert_eq!(g.cpu.run(), Exit::Fault { pc: data, fault: Fault::Access { addr: data, access: Access::Execute } });
}

#[test]
fn rip_relative_operands() {
    let mut g = guest(0x01C0_0000, |a, _| {
        let mut val = a.create_label();
        a.mov(rax, qword_ptr(val)).unwrap();
        a.lea(rbx, qword_ptr(val)).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut val).unwrap();
        a.dq(&[0x1122_3344_5566_7788]).unwrap();
    });
    expect_syscall(&mut g);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0x1122_3344_5566_7788);
    assert_eq!(g.cpu.state().gpr[reg::RBX], g.code + 16, "lea must yield the guest address");
}

#[test]
fn vector_state_persists_across_runs() {
    let mut g = guest(0x01D0_0000, |a, _| {
        a.paddq(xmm0, xmm1).unwrap();
        a.syscall().unwrap();
        a.paddq(xmm0, xmm1).unwrap();
        a.syscall().unwrap();
    });
    g.cpu.set_xmm(0, 10);
    g.cpu.set_xmm(1, 3);
    expect_syscall(&mut g);
    assert_eq!(g.cpu.xmm(0) as u64, 13);
    expect_syscall(&mut g);
    assert_eq!(g.cpu.xmm(0) as u64, 16);
}

#[test]
fn engine_write_invalidates_translations() {
    let mut g = guest(0x01E0_0000, |a, _| {
        a.mov(eax, 1).unwrap();
        a.syscall().unwrap();
    });
    expect_syscall(&mut g);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1);
    g.engine.write(g.code + 1, &2u32.to_le_bytes()).unwrap(); // mov eax, 2
    g.cpu.state_mut().rip = g.code;
    expect_syscall(&mut g);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 2);
}

#[test]
fn unsupported_is_reported_before_executing() {
    let mut g = guest(0x01F0_0000, |a, _| {
        a.mov(eax, 7).unwrap();
        a.lsl(eax, ecx).unwrap(); // descriptor-table instructions are not virtualized
    });
    match g.cpu.run() {
        Exit::Unsupported { pc, .. } => assert_eq!(pc, g.code + 5),
        e => panic!("{e:?}"),
    }
    assert_eq!(g.cpu.state().gpr[reg::RAX], 7);
    assert_eq!(g.cpu.state().rip, g.code + 5);
}

#[test]
fn unusual_loop_is_reported_after_prior_instructions_retire() {
    let mut g = guest(0x01F8_0000, |a, _| {
        a.inc(rax).unwrap();
        a.db(&[0x67, 0xE2, 0xFD]).unwrap(); // addr32 loop in 64-bit mode
    });
    match g.cpu.run() {
        Exit::Unsupported { pc, .. } => assert_eq!(pc, g.code + 3),
        e => panic!("{e:?}"),
    }
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1);
    assert_eq!(g.cpu.state().rip, g.code + 3);
}

#[test]
fn rip_relative_lea_of_an_instruction_in_the_same_block() {
    // The address of the block's own first instruction, as obfuscated code takes it: the result
    // is the guest address, not where the translation of that instruction lives.
    let mut g = guest_l(0x0200_0000, |a, _| {
        let mut first = a.create_label();
        a.set_label(&mut first).unwrap();
        a.mov(eax, 1).unwrap();
        a.add(eax, 2).unwrap();
        a.lea(rdx, qword_ptr(first)).unwrap();
        a.syscall().unwrap();
        vec![first]
    });
    expect_syscall(&mut g);
    assert_eq!(g.labels[0], g.code);
    assert_eq!(g.cpu.state().gpr[reg::RDX], g.code);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 3);
}

/// smsw, sgdt, sidt, sldt, str into `[base]`: msw @0, gdtr @8, idtr @24, ldtr @40, tr @48.
fn system_reads(a: &mut CodeAssembler, base: u64) {
    a.mov(rcx, base).unwrap();
    a.smsw(word_ptr(rcx)).unwrap();
    a.sgdt(ptr(rcx + 8)).unwrap();
    a.sidt(ptr(rcx + 24)).unwrap();
    a.sldt(word_ptr(rcx + 40)).unwrap();
    a.str(word_ptr(rcx + 48)).unwrap();
}

#[test]
fn system_table_reads_match_native() {
    let mut g = guest(0x0210_0000, |a, d| {
        system_reads(a, d);
        a.syscall().unwrap();
    });
    match g.cpu.run() {
        Exit::Syscall { .. } => {}
        // A host with UMIP enabled makes them #GP, as it does for a native process.
        Exit::Fault { fault: Fault::Privileged | Fault::GeneralProtection, .. } => return,
        e => panic!("{e:?}"),
    }
    let mut guest_out = [0u8; 56];
    g.engine.read(g.code + 0x1_0000, &mut guest_out).unwrap();

    // The same instructions natively, in this process (they just ran without faulting here).
    let mut native = [0u8; 56];
    let mut a = CodeAssembler::new(64).unwrap();
    system_reads(&mut a, native.as_mut_ptr() as u64);
    a.ret().unwrap();
    let code = a.assemble(0).unwrap();
    let exec = native_exec(&code);
    // SAFETY: position-independent code that only stores into `native`.
    unsafe { core::mem::transmute::<u64, extern "C" fn()>(exec)() };

    let word = |b: &[u8], o: usize| u16::from_le_bytes([b[o], b[o + 1]]);
    for (name, o) in [("msw", 0), ("gdt limit", 8), ("idt limit", 24), ("ldtr", 40), ("tr", 48)] {
        assert_eq!(word(&guest_out, o), word(&native, o), "{name}");
    }
    // Per-CPU tables: only check that the bases are kernel addresses like the native ones.
    let qword = |b: &[u8], o: usize| u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
    for o in [10, 26] {
        assert_eq!(qword(&guest_out, o) >> 63, qword(&native, o) >> 63);
    }
}

/// Copy `code` into fresh executable memory of this process.
fn native_exec(code: &[u8]) -> u64 {
    #[cfg(windows)]
    {
        extern "system" {
            fn VirtualAlloc(addr: *mut core::ffi::c_void, size: usize, kind: u32, prot: u32) -> *mut core::ffi::c_void;
        }
        // SAFETY: a fresh RWX allocation, filled before it runs.
        unsafe {
            let p = VirtualAlloc(core::ptr::null_mut(), 0x1000, 0x3000, 0x40) as *mut u8;
            assert!(!p.is_null(), "VirtualAlloc");
            core::ptr::copy_nonoverlapping(code.as_ptr(), p, code.len());
            p as u64
        }
    }
    #[cfg(not(windows))]
    {
        extern "C" {
            fn mmap(addr: *mut core::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut core::ffi::c_void;
        }
        // SAFETY: a fresh RWX private mapping, filled before it runs.
        unsafe {
            let p = mmap(core::ptr::null_mut(), 0x1000, 7, 0x02 | 0x20, -1, 0) as *mut u8;
            assert!(p as isize != -1, "mmap");
            core::ptr::copy_nonoverlapping(code.as_ptr(), p, code.len());
            p as u64
        }
    }
}
