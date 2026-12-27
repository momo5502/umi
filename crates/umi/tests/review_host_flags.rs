#![cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]

use iced_x86::code_asm::*;
use std::process::{Command, Stdio};
use umi::{reg, Engine, Exit, Fault, Prot, Vcpu};

const AC: u64 = 1 << 18;
const DF: u64 = 1 << 10;
const CHILD_ENV: &str = "UMI_REVIEW_HOST_FLAGS_CHILD";

fn isolated(name: &str, run: impl FnOnce()) {
    if std::env::var(CHILD_ENV).as_deref() == Ok(name) {
        run();
        return;
    }
    let status = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", name, "--nocapture"])
        .env(CHILD_ENV, name)
        .stdin(Stdio::null())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit())
        .status()
        .unwrap();
    assert!(status.success(), "guest flag cleanup child failed: {status}");
}

fn check_exit(base: u64, flags: u64, fault: bool) {
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RX).unwrap();
    engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    if fault {
        a.div(ecx).unwrap();
    }
    a.syscall().unwrap();
    engine.write(base, &a.assemble(base).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = base + 0x1_ff00;
    cpu.state_mut().rflags = 0x202 | flags;

    let exit = cpu.run();
    let host_flags: u64;
    unsafe {
        core::arch::asm!(
            "pushfq",
            "pop {flags}",
            "push {flags}",
            "and qword ptr [rsp], {mask}",
            "popfq",
            flags = out(reg) host_flags,
            mask = const !((AC | DF) as i32),
        );
    }
    assert_eq!(host_flags & (AC | DF), 0);
    assert_eq!(cpu.state().rflags & (AC | DF), flags);
    if fault {
        assert_eq!(exit, Exit::Fault { pc: base, fault: Fault::DivideError });
        assert_eq!(cpu.state().rip, base);
    } else {
        assert!(matches!(exit, Exit::Syscall { pc, .. } if pc == base));
    }
}

#[test]
fn normal_exit_clears_host_ac_and_df_without_changing_guest_flags() {
    isolated("normal_exit_clears_host_ac_and_df_without_changing_guest_flags", || {
        for (i, flags) in [AC, DF, AC | DF].into_iter().enumerate() {
            check_exit(0x2600_0000 + i as u64 * 0x10_0000, flags, false);
        }
    });
}

#[test]
fn fault_exit_clears_host_ac_and_df_without_changing_guest_flags() {
    isolated("fault_exit_clears_host_ac_and_df_without_changing_guest_flags", || {
        for (i, flags) in [AC, DF, AC | DF].into_iter().enumerate() {
            check_exit(0x2700_0000 + i as u64 * 0x10_0000, flags, true);
        }
    });
}
