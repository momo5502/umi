use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Barrier};
use umi::{reg, Engine, Prot, Vcpu};

#[test]
fn dropping_vcpus_during_code_invalidation_preserves_memory_and_live_state() {
    let engine = Engine::new().unwrap();
    let code = 0x0e20_0000;
    engine.map(code, 0x1_0000, Prot::RX).unwrap();
    let barrier = Arc::new(Barrier::new(2));
    let done = Arc::new(AtomicBool::new(false));
    let writer = {
        let (engine, barrier, done) = (engine.clone(), barrier.clone(), done.clone());
        std::thread::spawn(move || {
            engine.write(code, &0_u64.to_le_bytes()).unwrap();
            barrier.wait();
            let mut value = 0_u64;
            while !done.load(Ordering::Acquire) && value < 100_000 {
                value += 1;
                engine.write(code, &value.to_le_bytes()).unwrap();
            }
            value
        })
    };
    barrier.wait();
    for i in 0..1000_u64 {
        let mut cpu = Vcpu::new(&engine).unwrap();
        let marker = 0xa55a_0123_4567_0000 | i;
        cpu.state_mut().gpr[reg::RAX] = marker;
        std::thread::yield_now();
        assert_eq!(cpu.state().gpr[reg::RAX], marker);
        drop(cpu);
    }
    done.store(true, Ordering::Release);
    let expected = writer.join().unwrap();
    let mut stored = [0; 8];
    engine.read(code, &mut stored).unwrap();
    assert_eq!(u64::from_le_bytes(stored), expected);
}
