#![cfg(all(target_arch = "x86_64", any(windows, target_os = "linux")))]

use iced_x86::code_asm::*;
use std::process::{Command, Stdio};
use umi::{reg, Engine, Exit, Fault, Prot, Vcpu};

const AC: u64 = 1 << 18;
const DF: u64 = 1 << 10;
const CHILD_ENV: &str = "UMI_REVIEW_HOST_FLAGS_CHILD";

fn isolated(name: &str, run: impl FnOnce()) {
    if std::env::var(CHILD_ENV).as_deref() == Ok(name) {
        #[cfg(windows)]
        crash_diagnostics::install();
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
    eprintln!("checking guest flags={flags:#x}, fault={fault}");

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

#[cfg(windows)]
mod crash_diagnostics {
    use windows_sys::Win32::System::Diagnostics::Debug::{ReadProcessMemory, SetUnhandledExceptionFilter, EXCEPTION_POINTERS};
    use windows_sys::Win32::System::LibraryLoader::GetModuleFileNameW;
    use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    pub fn install() {
        unsafe { SetUnhandledExceptionFilter(Some(entry)); }
    }

    #[unsafe(naked)]
    unsafe extern "system" fn entry(_info: *const EXCEPTION_POINTERS) -> i32 {
        core::arch::naked_asm!(
            "pushfq",
            "and qword ptr [rsp], {mask}",
            "popfq",
            "jmp {body}",
            mask = const !((super::AC | super::DF) as i32),
            body = sym report,
        );
    }

    unsafe extern "system" fn report(info: *const EXCEPTION_POINTERS) -> i32 {
        let context = &*(*info).ContextRecord;
        let exception = &*(*info).ExceptionRecord;
        let mut region: MEMORY_BASIC_INFORMATION = core::mem::zeroed();
        VirtualQuery(context.Rip as *const _, &mut region, core::mem::size_of_val(&region));
        let mut name = [0u16; 512];
        let length = GetModuleFileNameW(region.AllocationBase, name.as_mut_ptr(), name.len() as u32);
        eprintln!(
            "unhandled code={:#x} rip={:#x} rsp={:#x} flags={:#x} module={} base={:#x} offset={:#x} parameters={:x?}",
            exception.ExceptionCode as u32, context.Rip, context.Rsp, context.EFlags,
            String::from_utf16_lossy(&name[..length as usize]), region.AllocationBase as usize,
            context.Rip.wrapping_sub(region.AllocationBase as u64),
            &exception.ExceptionInformation[..exception.NumberParameters.min(15) as usize],
        );
        let mut instructions = [0u8; 32];
        let mut copied = 0;
        ReadProcessMemory(GetCurrentProcess(), context.Rip as *const _, instructions.as_mut_ptr().cast(), instructions.len(), &mut copied);
        eprintln!("instructions={:02x?}", &instructions[..copied]);
        let mut stack = [0u64; 32];
        ReadProcessMemory(GetCurrentProcess(), context.Rsp as *const _, stack.as_mut_ptr().cast(), core::mem::size_of_val(&stack), &mut copied);
        eprintln!("stack={:x?}", &stack[..copied / 8]);
        0
    }
}
