use iced_x86::code_asm::*;
use std::process::{Command, Stdio};
use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};
use umi::{reg, Engine, Exit, Prot, Vcpu};

const CHILD_ENV: &str = "UMI_REVIEW_CROSS_INVALIDATION_CHILD";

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
