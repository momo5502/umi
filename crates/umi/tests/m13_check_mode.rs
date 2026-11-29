//! Checked code: blocks from guest-writable code check their own source bytes instead of the page
//! being write-protected. Ranges 0x0A10_0000..0x0A80_0000 (m6's code page is at 0x0A00_0000).

use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::Arc;
use umi::{reg, Engine, Exit, Mode, Prot, Vcpu};

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    base: u64,
}

/// Code RX at `base` (one page), a separate RWX "JIT" page at base+0x1000, stack at base+0x2_0000.
fn guest(base: u64, bits: u32) -> Guest {
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RX).unwrap();
    engine.map(base + 0x1000, 0x1000, Prot::RWX).unwrap();
    engine.map(base + 0x2_0000, 0x1_0000, Prot::RW).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    if bits == 32 {
        cpu.set_mode(Mode::X86);
    }
    cpu.state_mut().gpr[reg::RSP] = base + 0x2_FF00;
    cpu.state_mut().rip = base;
    Guest { engine, cpu, base }
}

fn put(g: &Guest, at: u64, bits: u32, f: impl FnOnce(&mut CodeAssembler) -> Vec<CodeLabel>) -> Vec<u64> {
    let mut a = CodeAssembler::new(bits).unwrap();
    let ls = f(&mut a);
    let res = a.assemble_options(at, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    g.engine.write(at, &res.inner.code_buffer).unwrap();
    ls.iter().map(|l| res.label_ip(l).unwrap()).collect()
}

/// The JIT pattern: call a function on the RWX page, then patch its imm32; `n` rounds.
fn jit_loop(g: &Guest, n: u32) {
    let f = g.base + 0x1000;
    put(g, g.base, 64, |a| {
        let mut top = a.create_label();
        a.xor(ebx, ebx).unwrap();
        a.mov(esi, n).unwrap();
        a.mov(rdi, f + 1).unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(rax, f).unwrap();
        a.call(rax).unwrap();
        a.add(rbx, rax).unwrap();
        a.add(dword_ptr(rdi), 1).unwrap();
        a.dec(esi).unwrap();
        a.jnz(top).unwrap();
        a.syscall().unwrap();
        vec![]
    });
    g.engine.write(f, &[0xB8, 0, 0, 0, 0, 0xC3]).unwrap(); // mov eax, imm32 ; ret
}

#[test]
fn hot_jit_page_stops_faulting_and_stays_exact() {
    let mut g = guest(0x0A10_0000, 64);
    jit_loop(&g, 300);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RBX], (0..300u64).sum::<u64>());
    let s = g.cpu.stats;
    assert!(s.checked_blocks_translated > 0, "{s:?}");
    assert!(s.entry_check_mismatches >= 250, "every rewrite is caught by an entry check: {s:?}");
}

#[test]
fn exact_budget_in_check_mode() {
    let mut g = guest(0x0A20_0000, 64);
    jit_loop(&g, 300);
    // Run to completion once for reference, then with a budget that stops mid-way.
    let total = {
        let mut probe = guest(0x0A28_0000, 64);
        jit_loop(&probe, 300);
        probe.cpu.set_budget(Some(u64::MAX / 4));
        assert!(matches!(probe.cpu.run(), Exit::Syscall { .. }));
        u64::MAX / 4 - probe.cpu.budget_left().unwrap()
    };
    g.cpu.set_budget(Some(total - 1));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().rip, g.base + 0x27, "stopped exactly at the final syscall");
    assert!(g.cpu.stats.checked_blocks_translated > 0);
}

#[test]
fn a_store_into_the_rest_of_the_current_block_side_exits() {
    let mut g = guest(0x0A30_0000, 64);
    jit_loop(&g, 50); // heat the JIT page into check mode
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert!(g.cpu.stats.checked_blocks_translated > 0);
    // A block on the check page that patches its own next instruction, then runs it.
    let f = g.base + 0x1000;
    let ls = put(&g, f + 0x100, 64, |a| {
        let mut imm = a.create_label();
        a.mov(byte_ptr(imm), 7).unwrap();
        a.db(&[0xB8]).unwrap(); // mov eax, imm32
        a.set_label(&mut imm).unwrap();
        a.dd(&[1]).unwrap();
        a.syscall().unwrap();
        vec![]
    });
    let _ = ls;
    g.cpu.state_mut().rip = f + 0x100;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 7, "the patched instruction ran, not the stale one");
}

#[test]
fn partial_rep_into_the_current_block_then_fault_leaves_nothing_stale() {
    let mut g = guest(0x0A40_0000, 64);
    jit_loop(&g, 50);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    let f = g.base + 0x1000;
    // rep movsb copies 8 bytes from the last 4 bytes of the stack mapping: the first 4 land on
    // `mov eax, imm32`'s immediate later in this block, then the source read faults.
    let src = g.base + 0x3_0000 - 4;
    g.engine.write(src, &[9; 4]).unwrap();
    let ls = put(&g, f + 0x800, 64, |a| {
        let mut imm = a.create_label();
        a.rep().movsb().unwrap();
        a.db(&[0xB8]).unwrap();
        a.set_label(&mut imm).unwrap();
        a.dd(&[1]).unwrap();
        a.syscall().unwrap();
        vec![imm]
    });
    let s = g.cpu.state_mut();
    s.rip = f + 0x800;
    s.gpr[reg::RSI] = src;
    s.gpr[reg::RDI] = ls[0];
    s.gpr[reg::RCX] = 8;
    assert!(matches!(g.cpu.run(), Exit::Fault { .. }));
    // Skip the rest of the rep and execute the patched instruction.
    g.cpu.state_mut().gpr[reg::RCX] = 0;
    let e = g.cpu.run();
    assert!(matches!(e, Exit::Syscall { .. }), "{e:?} rip={:#x}", g.cpu.state().rip);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0x0909_0909);
}

#[test]
fn block_ending_at_a_page_boundary_checks_exactly_its_bytes() {
    // A 3-byte block at the very end of the check page, with nothing mapped after it: the source
    // check must not read past it.
    let mut g = guest(0x0A50_0000, 64);
    jit_loop(&g, 50);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    let f = g.base + 0x1000;
    put(&g, f + 0xFFD, 64, |a| {
        a.db(&[0xB0, 5, 0xC3]).unwrap(); // mov al, 5 ; ret
        vec![]
    });
    // Call it from the RX page and come back to a syscall.
    put(&g, g.base + 0x800, 64, |a| {
        a.mov(rax, f + 0xFFD).unwrap();
        a.call(rax).unwrap();
        a.syscall().unwrap();
        vec![]
    });
    g.cpu.state_mut().rip = g.base + 0x800;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX] & 0xFF, 5);
    g.engine.write(f + 0xFFE, &[6]).unwrap();
    g.cpu.state_mut().rip = g.base + 0x800;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX] & 0xFF, 6, "Engine::write in check mode is seen");
}

#[test]
fn a_store_into_writable_code_leaves_the_stack_below_rsp_alone() {
    // A store into code on a writable page must not fault on the host: the host's exception
    // dispatch would write its frame below the guest's stack pointer, over data kept there.
    let mut g = guest(0x0A60_0000, 64);
    let f = g.base + 0x1000;
    put(&g, f, 64, |a| {
        a.mov(rax, 0x1122_3344_5566_7788u64).unwrap();
        a.mov(qword_ptr(rsp - 0x600), rax).unwrap();
        a.mov(byte_ptr(rcx + 0x800), 0x90).unwrap();
        a.mov(rax, qword_ptr(rsp - 0x600)).unwrap();
        a.ret().unwrap();
        vec![]
    });
    put(&g, g.base, 64, |a| {
        let mut top = a.create_label();
        a.mov(esi, 5).unwrap();
        a.xor(ebx, ebx).unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(rcx, f).unwrap();
        a.call(rcx).unwrap();
        a.mov(rdx, 0x1122_3344_5566_7788u64).unwrap();
        a.cmp(rax, rdx).unwrap();
        a.setne(dl).unwrap();
        a.movzx(edx, dl).unwrap();
        a.add(ebx, edx).unwrap();
        a.dec(esi).unwrap();
        a.jnz(top).unwrap();
        a.syscall().unwrap();
        vec![]
    });
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RBX], 0, "every call found its value below RSP");
}

#[test]
fn a_vcpu_sees_code_another_vcpu_patched_once_it_serializes() {
    // Cross-modifying code (SDM 8.1.3): vCPU B patches f's immediate and raises a flag; vCPU A waits
    // for the flag, executes CPUID and calls f, which must return the new immediate.
    const ROUNDS: u32 = 200;
    let base = 0x0A70_0000u64;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x2000, Prot::RX).unwrap();
    let f = base + 0x2000;
    engine.map(f, 0x1000, Prot::RWX).unwrap();
    let data = base + 0x1_0000;
    engine.map(data, 0x1_0000, Prot::RW).unwrap();
    let (flag, ack, results) = (data, data + 4, data + 0x100);
    engine.write(f, &[0xB8, 0, 0, 0, 0, 0xC3]).unwrap(); // mov eax, imm32 ; ret

    let assemble = |at: u64, build: &dyn Fn(&mut CodeAssembler)| {
        let mut a = CodeAssembler::new(64).unwrap();
        build(&mut a);
        engine.write(at, &a.assemble(at).unwrap()).unwrap();
    };
    let reader = base;
    assemble(reader, &|a| {
        let (mut top, mut wait, mut done) = (a.create_label(), a.create_label(), a.create_label());
        a.mov(rax, f).unwrap();
        a.call(rax).unwrap(); // translate f before the first patch
        a.xor(esi, esi).unwrap();
        a.set_label(&mut top).unwrap();
        a.inc(esi).unwrap();
        a.cmp(esi, ROUNDS + 1).unwrap();
        a.je(done).unwrap();
        a.set_label(&mut wait).unwrap();
        a.mov(rdi, flag).unwrap();
        a.mov(eax, dword_ptr(rdi)).unwrap();
        a.cmp(eax, esi).unwrap();
        a.jne(wait).unwrap();
        a.xor(eax, eax).unwrap();
        a.cpuid().unwrap();
        a.mov(rax, f).unwrap();
        a.call(rax).unwrap();
        a.mov(rdi, results).unwrap();
        a.mov(dword_ptr(rdi + rsi * 4), eax).unwrap();
        a.mov(rdi, ack).unwrap();
        a.mov(dword_ptr(rdi), esi).unwrap();
        a.jmp(top).unwrap();
        a.set_label(&mut done).unwrap();
        a.syscall().unwrap();
    });
    let writer = base + 0x1000;
    assemble(writer, &|a| {
        let (mut top, mut wait, mut done) = (a.create_label(), a.create_label(), a.create_label());
        a.xor(esi, esi).unwrap();
        a.set_label(&mut top).unwrap();
        a.inc(esi).unwrap();
        a.cmp(esi, ROUNDS + 1).unwrap();
        a.je(done).unwrap();
        a.mov(rdi, f + 1).unwrap();
        a.mov(dword_ptr(rdi), esi).unwrap();
        a.mov(rdi, flag).unwrap();
        a.mov(dword_ptr(rdi), esi).unwrap();
        a.set_label(&mut wait).unwrap();
        a.mov(rdi, ack).unwrap();
        a.mov(eax, dword_ptr(rdi)).unwrap();
        a.cmp(eax, esi).unwrap();
        a.jne(wait).unwrap();
        a.jmp(top).unwrap();
        a.set_label(&mut done).unwrap();
        a.syscall().unwrap();
    });

    let run = |rip: u64, stack: u64| {
        let engine = engine.clone();
        std::thread::spawn(move || {
            let mut cpu = Vcpu::new(&engine).unwrap();
            cpu.state_mut().rip = rip;
            cpu.state_mut().gpr[reg::RSP] = stack;
            cpu.set_budget(Some(1_000_000_000)); // a bound in case a stale translation spins forever
            cpu.run()
        })
    };
    let a = run(reader, data + 0x8000);
    let b = run(writer, data + 0xC000);
    assert!(matches!(a.join().unwrap(), Exit::Syscall { .. }));
    assert!(matches!(b.join().unwrap(), Exit::Syscall { .. }));
    let mut out = vec![0u8; (ROUNDS as usize + 1) * 4];
    engine.read(results, &mut out).unwrap();
    for round in 1..=ROUNDS {
        let i = round as usize * 4;
        assert_eq!(u32::from_le_bytes(out[i..i + 4].try_into().unwrap()), round, "round {round}");
    }
}

#[test]
fn a_source_check_chunk_of_0x8000_0000_encodes() {
    // Seven NOPs, `add eax, 0x8000_0000`, then the syscall: the source check compares the immediate
    // as a 4-byte chunk of exactly 0x8000_0000 (x64: after one 8-byte chunk; x86: the third).
    for (base, bits) in [(0x0A74_0000u64, 64u32), (0x0A78_0000, 32)] {
        let mut g = guest(base, bits);
        let f = g.base + 0x1000;
        let mut code = vec![0x90; 7];
        code.extend_from_slice(&[0x05, 0, 0, 0, 0x80]);
        code.extend_from_slice(if bits == 64 { &[0x0F, 0x05] } else { &[0x0F, 0x34] });
        g.engine.write(f, &code).unwrap();
        g.cpu.state_mut().rip = f;
        g.cpu.state_mut().gpr[reg::RAX] = 1;
        assert!(matches!(g.cpu.run(), Exit::Syscall { .. }), "{bits}-bit");
        assert_eq!(g.cpu.state().gpr[reg::RAX] as u32, 0x8000_0001, "{bits}-bit");
    }
}

#[test]
fn x86_check_mode() {
    let mut g = guest(0x0A68_0000, 32);
    let f = g.base + 0x1000;
    put(&g, g.base, 32, |a| {
        let mut top = a.create_label();
        a.xor(ebx, ebx).unwrap();
        a.mov(esi, 200).unwrap();
        a.mov(edi, (f + 1) as u32).unwrap();
        a.set_label(&mut top).unwrap();
        a.mov(eax, f as u32).unwrap();
        a.call(eax).unwrap();
        a.add(ebx, eax).unwrap();
        a.add(dword_ptr(edi), 1).unwrap();
        a.dec(esi).unwrap();
        a.jnz(top).unwrap();
        a.sysenter().unwrap();
        vec![]
    });
    g.engine.write(f, &[0xB8, 0, 0, 0, 0, 0xC3]).unwrap();
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RBX] as u32, (0..200u32).sum::<u32>());
    assert!(g.cpu.stats.checked_blocks_translated > 0);
}
