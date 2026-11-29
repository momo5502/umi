//! Several vCPUs on one engine, on different host threads. Ranges 0x0A80_0000..0x0AF0_0000.

use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use umi::{reg, Engine, Exit, Prot, Vcpu};

#[test]
fn a_code_write_reaches_a_vcpu_spinning_in_linked_code() {
    // Shared RWX code: `spin` loops calling `f` until f returns nonzero. Another vCPU (on another
    // thread) patches f's immediate from 0 to 1. Without cross-vCPU invalidation the spinner would
    // keep running its stale translation of f forever.
    let base = 0x0A80_0000u64;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1_0000, Prot::RWX).unwrap();
    engine.map(base + 0x1_0000, 0x2_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    let (mut spin, mut f, mut imm, mut writer) = (a.create_label(), a.create_label(), a.create_label(), a.create_label());
    a.set_label(&mut spin).unwrap();
    let top = spin;
    a.call(f).unwrap();
    a.test(eax, eax).unwrap();
    a.jz(top).unwrap();
    a.syscall().unwrap();
    a.set_label(&mut f).unwrap();
    a.db(&[0xB8]).unwrap(); // mov eax, imm32
    a.set_label(&mut imm).unwrap();
    a.dd(&[0]).unwrap();
    a.ret().unwrap();
    a.set_label(&mut writer).unwrap();
    a.mov(dword_ptr(imm), 1).unwrap(); // a guest store into f
    a.syscall().unwrap();
    let res = a.assemble_options(base, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(base, &res.inner.code_buffer).unwrap();
    let (spin, writer) = (res.label_ip(&spin).unwrap(), res.label_ip(&writer).unwrap());

    let started = Arc::new(AtomicBool::new(false));
    let spinner = {
        let (engine, started) = (engine.clone(), started.clone());
        std::thread::spawn(move || {
            let mut cpu = Vcpu::new(&engine).unwrap();
            cpu.state_mut().rip = spin;
            cpu.state_mut().gpr[reg::RSP] = base + 0x1_FF00;
            cpu.set_budget(Some(4_000_000_000)); // a bound in case invalidation fails
            started.store(true, Ordering::Release);
            let t0 = Instant::now();
            let e = cpu.run();
            (e, t0.elapsed())
        })
    };
    while !started.load(Ordering::Acquire) {
        std::thread::yield_now();
    }
    std::thread::sleep(Duration::from_millis(50)); // let it reach its linked loop
    let mut w = Vcpu::new(&engine).unwrap();
    w.state_mut().rip = writer;
    w.state_mut().gpr[reg::RSP] = base + 0x2_FF00;
    assert!(matches!(w.run(), Exit::Syscall { .. }));
    let (e, took) = spinner.join().unwrap();
    assert!(matches!(e, Exit::Syscall { .. }), "spinner saw the new code: {e:?} after {took:?}");
}

#[test]
fn independent_vcpus_run_concurrently() {
    let base = 0x0A90_0000u64;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1_0000, Prot::RX).unwrap();
    engine.map(base + 0x1_0000, 0x8_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    let mut top = a.create_label();
    a.xor(eax, eax).unwrap();
    a.set_label(&mut top).unwrap();
    a.add(rax, rbx).unwrap();
    a.dec(ecx).unwrap();
    a.jnz(top).unwrap();
    a.syscall().unwrap();
    engine.write(base, &a.assemble(base).unwrap()).unwrap();
    let threads: Vec<_> = (0..8u64)
        .map(|i| {
            let engine = engine.clone();
            std::thread::spawn(move || {
                let mut cpu = Vcpu::new(&engine).unwrap();
                cpu.state_mut().rip = base;
                cpu.state_mut().gpr[reg::RSP] = base + 0x1_0000 + (i + 1) * 0x1_0000 - 0x100;
                cpu.state_mut().gpr[reg::RBX] = i + 1;
                cpu.state_mut().gpr[reg::RCX] = 10_000_000;
                assert!(matches!(cpu.run(), Exit::Syscall { .. }));
                cpu.state().gpr[reg::RAX]
            })
        })
        .collect();
    for (i, t) in threads.into_iter().enumerate() {
        assert_eq!(t.join().unwrap(), (i as u64 + 1) * 10_000_000);
    }
}

#[test]
fn vcpus_invalidating_each_other_concurrently_dont_deadlock() {
    // Two vCPUs on two threads each store into a shared RWX code page in a loop: every store is an
    // SMC event that invalidates the other vCPU while it runs.
    let base = 0x0AA0_0000u64;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1_0000, Prot::RWX).unwrap();
    engine.map(base + 0x1_0000, 0x2_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    let mut top = a.create_label();
    let mut cell = a.create_label();
    a.set_label(&mut top).unwrap();
    a.add(dword_ptr(cell), 1).unwrap(); // store into the code page
    a.dec(ecx).unwrap();
    a.jnz(top).unwrap();
    a.syscall().unwrap();
    a.set_label(&mut cell).unwrap();
    a.dd(&[0]).unwrap();
    engine.write(base, &a.assemble(base).unwrap()).unwrap();
    let threads: Vec<_> = (0..2u64)
        .map(|i| {
            let engine = engine.clone();
            std::thread::spawn(move || {
                let mut cpu = Vcpu::new(&engine).unwrap();
                cpu.state_mut().rip = base;
                cpu.state_mut().gpr[reg::RSP] = base + 0x1_0000 + (i + 1) * 0x1_0000 - 0x100;
                cpu.state_mut().gpr[reg::RCX] = 300;
                let e = cpu.run();
                matches!(e, Exit::Syscall { .. })
            })
        })
        .collect();
    for t in threads {
        assert!(t.join().unwrap());
    }
    let mut v = [0u8; 4];
    engine.read(base + 0x10, &mut v).ok();
}

#[test]
fn an_invalidation_leaves_vcpus_without_code_in_the_range_linked() {
    let base = 0x0AE0_0000u64;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RX).unwrap();
    engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(eax, 1).unwrap();
    a.syscall().unwrap();
    engine.write(base, &a.assemble(base).unwrap()).unwrap();
    let run = |cpu: &mut Vcpu| {
        cpu.state_mut().rip = base;
        cpu.state_mut().gpr[reg::RSP] = base + 0x1_FF00;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    };
    let mut cpu = Vcpu::new(&engine).unwrap();
    run(&mut cpu);
    let _peer = Vcpu::new(&engine).unwrap();

    engine.protect_range(base + 0x1_0000, 0x1000, Prot::R).unwrap();
    run(&mut cpu);
    assert_eq!(cpu.stats.unlinked_by_peers, 0);

    engine.protect_range(base, 0x1000, Prot::RX).unwrap();
    run(&mut cpu);
    assert_eq!(cpu.stats.unlinked_by_peers, 1);
}

#[test]
fn a_block_translated_again_after_a_full_cache_flush_still_sees_code_changes() {
    let base = 0x0AE4_0000u64;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x2000, Prot::RX).unwrap();
    engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    let block = |value: u32, at: u64| {
        let mut a = CodeAssembler::new(64).unwrap();
        a.mov(eax, value).unwrap();
        a.syscall().unwrap();
        engine.write(at, &a.assemble(at).unwrap()).unwrap();
    };
    let run = |cpu: &mut Vcpu, at: u64| {
        cpu.state_mut().rip = at;
        cpu.state_mut().gpr[reg::RSP] = base + 0x1_FF00;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        cpu.state().gpr[reg::RAX]
    };
    block(1, base);
    block(2, base + 0x1000);
    let mut cpu = Vcpu::new(&engine).unwrap();
    assert_eq!(run(&mut cpu, base), 1);
    // The second block doesn't fit: translating it flushes and translates it again.
    cpu.shrink_code_caches(0);
    assert_eq!(run(&mut cpu, base + 0x1000), 2);
    assert_eq!(cpu.stats.cache_flushes, 1);

    block(3, base + 0x1000);
    assert_eq!(run(&mut cpu, base + 0x1000), 3);
}
