//! P1 M5: self-modifying code. Ranges 0x0900_0000..0x09F0_0000.

use iced_x86::code_asm::*;
use std::sync::Arc;
use umi::{reg, Access, Engine, Exit, Fault, Mode, Prot, Vcpu};

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    code: u64,
}

fn guest(base: u64, bits: u32, code_prot: Prot, f: impl FnOnce(&mut CodeAssembler)) -> Guest {
    let engine = Engine::new().expect("engine");
    let (code, stack) = (base, base + 0x2_0000);
    engine.map(code, 0x2_0000, code_prot).unwrap();
    engine.map(stack, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(bits).unwrap();
    f(&mut a);
    engine.write(code, &a.assemble(code).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    if bits == 32 {
        cpu.set_mode(Mode::X86);
    }
    cpu.state_mut().rip = code;
    cpu.state_mut().gpr[reg::RSP] = stack + 0xFF00;
    Guest { engine, cpu, code }
}

#[test]
fn store_into_the_running_block_takes_effect() {
    // mov byte [rip + imm_of_next_mov], 7 ; mov eax, 1 (patched to 7 before it runs) ; syscall
    let mut g = guest(0x0900_0000, 64, Prot::RWX, |a| {
        let mut target = a.create_label();
        a.mov(byte_ptr(target), 7).unwrap(); // C6 05 rel32 07: 7 bytes
        a.db(&[0xB8]).unwrap(); // mov eax, imm32
        a.set_label(&mut target).unwrap();
        a.dd(&[1]).unwrap();
        a.syscall().unwrap();
    });
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 7);
    assert!(g.cpu.stats.smc_invalidations >= 1);
}

#[test]
fn jit_style_rewrite_and_rerun() {
    // A loop that runs a generated function, then rewrites its immediate, 5 times.
    let mut g = guest(0x0910_0000, 64, Prot::RWX, |a| {
        let mut top = a.create_label();
        let mut func = a.create_label();
        let mut imm = a.create_label();
        a.xor(ebx, ebx).unwrap();
        a.mov(esi, 5).unwrap();
        a.set_label(&mut top).unwrap();
        a.call(func).unwrap();
        a.add(rbx, rax).unwrap();
        a.add(dword_ptr(imm), 10).unwrap(); // rewrite the function
        a.dec(esi).unwrap();
        a.jnz(top).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut func).unwrap();
        a.db(&[0xB8]).unwrap(); // mov eax, imm32
        a.set_label(&mut imm).unwrap();
        a.dd(&[1]).unwrap();
        a.ret().unwrap();
    });
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    // 1 + 11 + 21 + 31 + 41
    assert_eq!(g.cpu.state().gpr[reg::RBX], 105);
}

#[test]
fn x86_self_modification() {
    let mut g = guest(0x0920_0000, 32, Prot::RWX, |a| {
        a.mov(byte_ptr(0x0920_0000u32 + 11), 9).unwrap(); // C6 05 abs32 09: 7 bytes; patch imm below
        a.nop().unwrap();
        a.nop().unwrap();
        a.nop().unwrap();
        a.db(&[0xB8, 1, 0, 0, 0]).unwrap(); // at +10: mov eax, imm32 (imm at +11)
        a.sysenter().unwrap();
    });
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX] as u32, 9);
}

#[test]
fn stores_to_read_only_code_still_fault() {
    let mut g = guest(0x0930_0000, 64, Prot::RX, |a| {
        a.mov(byte_ptr(0x0930_0100u64), 1).unwrap();
    });
    g.cpu.state_mut().gpr[reg::RAX] = 0;
    match g.cpu.run() {
        Exit::Fault { pc, fault: Fault::Access { addr, access: Access::Write } } => {
            assert_eq!(pc, g.code);
            assert_eq!(addr, 0x0930_0100);
        }
        e => panic!("{e:?}"),
    }
}

#[test]
fn data_writes_near_code_keep_working() {
    // Data on the same RWX page as the loop: every store is an SMC event, but results stay right.
    let mut g = guest(0x0940_0000, 64, Prot::RWX, |a| {
        let mut top = a.create_label();
        let mut cell = a.create_label();
        a.mov(ecx, 100).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(qword_ptr(cell), 2).unwrap();
        a.dec(ecx).unwrap();
        a.jnz(top).unwrap();
        a.mov(rax, qword_ptr(cell)).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut cell).unwrap();
        a.dq(&[0]).unwrap();
    });
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 200);
    let _ = &g.engine;
}

#[test]
fn invalidation_is_per_page() {
    // A loop on an RX page calls a function on a separate RWX page and rewrites that function's
    // immediate each iteration. Only the function's block may be retranslated; the loop keeps its
    // translations and links, and the cache is never flushed.
    let base = 0x0950_0000u64;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RX).unwrap();
    engine.map(base + 0x1000, 0x1000, Prot::RWX).unwrap();
    engine.map(base + 0x2_0000, 0x1_0000, Prot::RW).unwrap();
    let f = base + 0x1000;
    let mut a = CodeAssembler::new(64).unwrap();
    let mut top = a.create_label();
    a.xor(ebx, ebx).unwrap();
    a.mov(esi, 200).unwrap();
    a.mov(rdi, f + 1).unwrap(); // f's imm32
    a.set_label(&mut top).unwrap();
    a.mov(rax, f).unwrap();
    a.call(rax).unwrap();
    a.add(rbx, rax).unwrap();
    a.add(dword_ptr(rdi), 1).unwrap(); // rewrite f
    a.dec(esi).unwrap();
    a.jnz(top).unwrap();
    a.syscall().unwrap();
    engine.write(base, &a.assemble(base).unwrap()).unwrap();
    engine.write(f, &[0xB8, 0, 0, 0, 0, 0xC3]).unwrap(); // mov eax, imm32 ; ret
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = base + 0x2_FF00;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RBX], (0..200u64).sum::<u64>());
    let s = cpu.stats;
    assert_eq!(s.cache_flushes, 0, "{s:?}");
    // f is retranslated once per rewrite (plus the single-stepped store); the loop's blocks aren't.
    assert!(s.blocks_translated < 200 * 3 + 10, "{s:?}");
    // Every rewrite is caught: by an SMC fault, or once the page is in check mode, by a check.
    // (The last rewrite follows the last call, so nothing needs to catch it.)
    assert!(s.smc_invalidations + s.entry_check_mismatches + s.post_store_check_exits >= 199, "{s:?}");
}
