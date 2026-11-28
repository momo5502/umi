use iced_x86::code_asm::*;
use std::process::{Command, Stdio};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};
use umi::{reg, Engine, Exit, Prot, Vcpu};

const CHILD_ENV: &str = "UMI_REVIEW_CROSS_INVALIDATION_CHILD";
const PUBLICATION_ENV: &str = "UMI_REVIEW_CODE_PUBLICATION_CHILD";

#[test]
fn simultaneous_vcpu_code_writes_complete_without_cross_suspension_deadlock() {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "cross_invalidation_child"])
        .env(CHILD_ENV, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let timeout = if cfg!(debug_assertions) { 120 } else { 10 };
    let deadline = Instant::now() + Duration::from_secs(timeout);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success(), "cross-invalidation child failed: {status}");
            return;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("cross-invalidation child deadlocked for {timeout} seconds");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
#[ignore = "launched by the bounded parent test"]
fn cross_invalidation_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let engine = Engine::new().unwrap();
    let base = 0x0e30_0000;
    engine.map(base, 0x1_0000, Prot::RWX).unwrap();
    engine.map(base + 0x1_0000, 0x2_0000, Prot::RW).unwrap();
    for i in 0..2_u64 {
        let pc = base + i * 0x1000;
        let mut a = CodeAssembler::new(64).unwrap();
        let mut top = a.create_label();
        a.mov(rdi, pc + 0x800).unwrap();
        a.set_label(&mut top).unwrap();
        let again = top;
        a.inc(byte_ptr(rdi)).unwrap();
        a.jmp(again).unwrap();
        engine.write(pc, &a.assemble(pc).unwrap()).unwrap();
    }
    let start = Arc::new(Barrier::new(3));
    let threads: Vec<_> = (0..2_u64)
        .map(|i| {
            let (engine, start) = (engine.clone(), start.clone());
            std::thread::spawn(move || {
                let pc = base + i * 0x1000;
                let mut cpu = Vcpu::new(&engine).unwrap();
                cpu.state_mut().rip = pc;
                cpu.state_mut().gpr[reg::RSP] = base + 0x1_ff00 + i * 0x1_0000;
                cpu.set_budget(Some(2001));
                start.wait();
                assert_eq!(cpu.run(), Exit::BudgetExhausted);
                let mut value = [0];
                engine.read(pc + 0x800, &mut value).unwrap();
                assert_eq!(value[0], 1000_u16 as u8);
            })
        })
        .collect();
    start.wait();
    for thread in threads {
        thread.join().unwrap();
    }
}

#[test]
fn published_code_is_not_stale_after_generation_is_observed() {
    let timeout = if cfg!(debug_assertions) { 120 } else { 10 };
    for attempt in 1..=5 {
        let mut child = Command::new(std::env::current_exe().unwrap())
            .args(["--ignored", "--exact", "code_publication_child"])
            .env(PUBLICATION_ENV, "1")
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(timeout);
        loop {
            if let Some(status) = child.try_wait().unwrap() {
                assert!(status.success(), "code-publication child attempt {attempt} failed: {status}");
                break;
            }
            if Instant::now() >= deadline {
                child.kill().unwrap();
                child.wait().unwrap();
                panic!("code-publication child attempt {attempt} did not finish in {timeout} seconds");
            }
            std::thread::sleep(Duration::from_millis(10));
        }
    }
}

#[test]
#[ignore = "launched by the bounded parent test"]
fn code_publication_child() {
    if std::env::var_os(PUBLICATION_ENV).is_none() {
        return;
    }
    let base = 0x0e70_0000_u64;
    let (reader, writer, function) = (base, base + 0x1000, base + 0x2003);
    let (generation, done) = (base + 0x3000, base + 0x3004);
    let engine = Engine::new().unwrap();
    engine.map(reader, 0x2000, Prot::RX).unwrap();
    engine.map(base + 0x2000, 0x1000, Prot::RWX).unwrap();
    engine.map(base + 0x3000, 0x1000, Prot::RW).unwrap();
    engine.map(base + 0x4000, 0x20000, Prot::RW).unwrap();
    // Align the changing imm32: `function + 1` is four-byte aligned.
    engine.write(function, &[0xb8, 0, 0, 0, 0, 0xc3]).unwrap();

    let mut r = CodeAssembler::new(64).unwrap();
    let (mut top, mut changed, mut fail) = (r.create_label(), r.create_label(), r.create_label());
    r.set_label(&mut top).unwrap();
    let again = top;
    r.mov(r8d, dword_ptr(generation)).unwrap();
    r.call(function).unwrap();
    r.mov(r9d, dword_ptr(generation)).unwrap();
    r.cmp(r8d, r9d).unwrap();
    r.jne(changed).unwrap();
    r.cmp(eax, r8d).unwrap();
    r.jne(fail).unwrap();
    r.set_label(&mut changed).unwrap();
    r.cmp(dword_ptr(done), 1).unwrap();
    r.jne(again).unwrap();
    r.xor(eax, eax).unwrap();
    r.syscall().unwrap();
    r.set_label(&mut fail).unwrap();
    r.mov(eax, 1).unwrap();
    r.syscall().unwrap();
    engine.write(reader, &r.assemble(reader).unwrap()).unwrap();

    let mut w = CodeAssembler::new(64).unwrap();
    let mut top = w.create_label();
    w.xor(eax, eax).unwrap();
    w.mov(ecx, 1000).unwrap();
    w.set_label(&mut top).unwrap();
    let again = top;
    w.inc(eax).unwrap();
    w.mov(dword_ptr(function + 1), eax).unwrap();
    w.mov(dword_ptr(generation), eax).unwrap();
    w.dec(ecx).unwrap();
    w.jnz(again).unwrap();
    w.mov(dword_ptr(done), 1).unwrap();
    w.syscall().unwrap();
    engine.write(writer, &w.assemble(writer).unwrap()).unwrap();

    let start = Arc::new(Barrier::new(3));
    let reader_thread = {
        let (engine, start) = (engine.clone(), start.clone());
        std::thread::spawn(move || {
            let mut cpu = Vcpu::new(&engine).unwrap();
            cpu.state_mut().rip = reader;
            cpu.state_mut().gpr[reg::RSP] = base + 0x13f00;
            start.wait();
            let exit = cpu.run();
            assert!(matches!(exit, Exit::Syscall { .. }));
            assert_eq!(cpu.state().gpr[reg::RAX], 0, "published generation used stale translated code");
        })
    };
    let writer_thread = {
        let (engine, start) = (engine.clone(), start.clone());
        std::thread::spawn(move || {
            let mut cpu = Vcpu::new(&engine).unwrap();
            cpu.state_mut().rip = writer;
            cpu.state_mut().gpr[reg::RSP] = base + 0x23f00;
            start.wait();
            assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        })
    };
    start.wait();
    writer_thread.join().unwrap();
    reader_thread.join().unwrap();
}
