#![cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]

use iced_x86::code_asm::*;
use std::process::{Command, Stdio};
use std::sync::Arc;
use umi::{reg, Engine, Exit, Fault, Mode, Prot, Vcpu};

const AC: u64 = 1 << 18;
const DF: u64 = 1 << 10;
const CHILD_ENV: &str = "UMI_REVIEW_HOST_FLAGS_CHILD";
const NATIVE_FLAGS: &[u64] = if cfg!(windows) { &[DF] } else { &[AC, DF, AC | DF] };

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

fn guest(base: u64, mode: Mode, emit: impl FnOnce(&mut CodeAssembler)) -> (Arc<Engine>, Vcpu) {
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RX).unwrap();
    engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(mode.bitness()).unwrap();
    emit(&mut a);
    engine.write(base, &a.assemble(base).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.set_mode(mode);
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = base + 0x1_ff00;
    (engine, cpu)
}

#[cfg(windows)]
fn syscall(a: &mut CodeAssembler, mode: Mode) {
    if mode == Mode::X64 {
        a.syscall().unwrap();
    } else {
        a.sysenter().unwrap();
    }
}

fn check_exit(base: u64, flags: u64, fault: bool) {
    let (_engine, mut cpu) = guest(base, Mode::X64, |a| {
        if fault {
            a.div(ecx).unwrap();
        }
        a.syscall().unwrap();
    });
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
fn normal_exit_preserves_guest_flags_and_clears_host_flags() {
    isolated("normal_exit_preserves_guest_flags_and_clears_host_flags", || {
        for (i, &flags) in NATIVE_FLAGS.iter().enumerate() {
            check_exit(0x2600_0000 + i as u64 * 0x10_0000, flags, false);
        }
    });
}

#[test]
fn fault_exit_preserves_guest_flags_and_clears_host_flags() {
    isolated("fault_exit_preserves_guest_flags_and_clears_host_flags", || {
        for (i, &flags) in NATIVE_FLAGS.iter().enumerate() {
            check_exit(0x2700_0000 + i as u64 * 0x10_0000, flags, true);
        }
    });
}

#[cfg(windows)]
#[test]
fn windows_ac_entry_is_unsupported_without_retiring_guest_code() {
    isolated("windows_ac_entry_is_unsupported_without_retiring_guest_code", || {
        for mode in [Mode::X86, Mode::X64] {
            for flags in [AC, AC | DF] {
                let base = 0x2800_0000;
                let (_engine, mut cpu) = guest(base, mode, |a| {
                    a.mov(eax, 7).unwrap();
                    syscall(a, mode);
                });
                cpu.state_mut().rflags = 0x202 | flags;
                cpu.state_mut().gpr[reg::RAX] = 0x1234;
                cpu.set_budget(Some(0));
                assert_eq!(cpu.run(), Exit::BudgetExhausted);
                cpu.set_budget(Some(2));
                assert!(matches!(cpu.run(), Exit::Unsupported { pc, .. } if pc == base));
                assert_eq!(cpu.state().rip, base);
                assert_eq!(cpu.state().gpr[reg::RAX], 0x1234);
                assert_eq!(cpu.state().rflags & (AC | DF), flags);
                assert_eq!(cpu.budget_left(), Some(2));
                cpu.state_mut().rflags &= !AC;
                assert!(matches!(cpu.run(), Exit::Syscall { .. }));
                assert_eq!(cpu.state().gpr[reg::RAX], 7);
                assert_eq!(cpu.budget_left(), Some(0));
            }
        }
    });
}

#[cfg(windows)]
#[test]
fn windows_guest_popf_enabling_ac_stops_before_the_next_instruction() {
    isolated("windows_guest_popf_enabling_ac_stops_before_the_next_instruction", || {
        for mode in [Mode::X86, Mode::X64] {
            let base = 0x2900_0000;
            let (_engine, mut cpu) = guest(base, mode, |a| {
                a.push((0x202 | AC) as i32).unwrap();
                if mode == Mode::X64 {
                    a.popfq().unwrap();
                } else {
                    a.popfd().unwrap();
                }
                a.mov(eax, 7).unwrap();
                syscall(a, mode);
            });
            let original_stack = cpu.state().gpr[reg::RSP];
            cpu.state_mut().gpr[reg::RAX] = 0x1234;
            cpu.set_budget(Some(5));
            assert!(matches!(cpu.run(), Exit::Unsupported { pc, .. } if pc == base + 6));
            assert_eq!(cpu.state().rip, base + 6);
            assert_eq!(cpu.state().gpr[reg::RAX], 0x1234);
            assert_eq!(cpu.state().gpr[reg::RSP], original_stack);
            assert_ne!(cpu.state().rflags & AC, 0);
            assert_eq!(cpu.budget_left(), Some(3));
            cpu.state_mut().rflags &= !AC;
            assert!(matches!(cpu.run(), Exit::Syscall { .. }));
            assert_eq!(cpu.state().gpr[reg::RAX], 7);
            assert_eq!(cpu.budget_left(), Some(1));
        }
    });
}
