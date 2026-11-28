use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use umi::{Engine, Prot};

const CHILD_ENV: &str = "UMI_REVIEW_READ_UNMAP_CHILD";

#[test]
fn overflowing_public_ranges_are_rejected() {
    let engine = Engine::new().unwrap();
    assert!(engine.map(!0x0fff, 0x2000, Prot::RW).is_err());

    let mapped = 0x0eb0_0000;
    engine.map(mapped, 0x1000, Prot::RWX).unwrap();
    let mut out = [0; 2];
    assert!(engine.read(u64::MAX, &mut out).is_err());
    assert!(engine.write(u64::MAX, &[1, 2]).is_err());
    assert!(!engine.is_executable(u64::MAX, 2));
}

#[test]
fn safe_read_racing_unmap_and_remap_does_not_crash_the_process() {
    let mut child = Command::new(std::env::current_exe().unwrap())
        .args(["--ignored", "--exact", "read_unmap_child"])
        .env(CHILD_ENV, "1")
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let timeout = if cfg!(debug_assertions) { 120 } else { 10 };
    let deadline = Instant::now() + Duration::from_secs(timeout);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            assert!(status.success(), "read/unmap child failed: {status}");
            return;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!("read/unmap child did not finish in {timeout} seconds");
        }
        std::thread::sleep(Duration::from_millis(10));
    }
}

#[test]
#[ignore = "launched by the bounded parent test"]
fn read_unmap_child() {
    if std::env::var_os(CHILD_ENV).is_none() {
        return;
    }
    let addr = 0x0eb0_0000;
    let engine = Engine::new().unwrap();
    engine.map(addr, 0x1000, Prot::RW).unwrap();
    let done = Arc::new(AtomicBool::new(false));
    let reader = {
        let (engine, done) = (engine.clone(), done.clone());
        std::thread::spawn(move || {
            let mut bytes = [0; 4096];
            while !done.load(Ordering::Acquire) {
                let _ = engine.read(addr, &mut bytes);
            }
        })
    };
    for _ in 0..1_000 {
        engine.unmap(addr).unwrap();
        engine.map(addr, 0x1000, Prot::RW).unwrap();
    }
    done.store(true, Ordering::Release);
    reader.join().unwrap();
}
