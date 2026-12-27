//! Fault capture for translated code (Windows VEH). The handler only captures and redirects
//! (ARCHITECTURE §11): it copies the host CONTEXT into the vCPU's context block, then continues at
//! the vCPU's `exit_from_handler` stub on the host stack. Recovering guest state from the host PC
//! happens later, in normal context, inside `Vcpu::run`.

use crate::context::Context;
use core::cell::Cell;
use std::sync::Once;
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, EXCEPTION_POINTERS};

thread_local! {
    /// The context block of the vCPU currently running on this thread, or null.
    static CURRENT: Cell<*mut Context> = const { Cell::new(core::ptr::null_mut()) };
}

pub struct CurrentGuard(*mut Context);

/// Marks `ctx` as running on this thread until the guard drops.
pub fn enter(ctx: *mut Context) -> CurrentGuard {
    let prev = CURRENT.with(|c| c.replace(ctx));
    CurrentGuard(prev)
}

impl Drop for CurrentGuard {
    fn drop(&mut self) {
        CURRENT.with(|c| c.set(self.0));
    }
}

static INSTALL: Once = Once::new();

pub fn install() {
    INSTALL.call_once(|| {
        // SAFETY: registers a process-wide first-in-line handler that is never removed.
        let h = unsafe { AddVectoredExceptionHandler(1, Some(handler)) };
        assert!(!h.is_null(), "AddVectoredExceptionHandler failed");
    });
}

const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

// Clear live guest flags before Rust's prologue or exception-handler code can access host memory.
#[unsafe(naked)]
unsafe extern "system" fn handler(_info: *mut EXCEPTION_POINTERS) -> i32 {
    core::arch::naked_asm!(
        "pushfq",
        "and qword ptr [rsp], {mask}",
        "popfq",
        "jmp {body}",
        mask = const !(0x40000_i32 | 0x400_i32),
        body = sym handle_exception,
    );
}

unsafe extern "system" fn handle_exception(info: *mut EXCEPTION_POINTERS) -> i32 {
    // Host GS (and with it TLS) is never changed while guest code runs, so TLS is usable here.
    let ctx = CURRENT.with(|c| c.get());
    if ctx.is_null() {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let ctx = &mut *ctx;
    let rec = &*(*info).ExceptionRecord;
    let cr = &mut *(*info).ContextRecord;
    let pc = cr.Rip;
    let n = ctx.cache_count as usize;
    if !ctx.cache_ranges[..n].iter().any(|&[lo, hi]| pc >= lo && pc < hi) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    ctx.state.gpr = [
        cr.Rax, cr.Rcx, cr.Rdx, cr.Rbx, cr.Rsp, cr.Rbp, cr.Rsi, cr.Rdi, cr.R8, cr.R9, cr.R10, cr.R11, cr.R12, cr.R13, cr.R14,
        cr.R15,
    ];
    ctx.state.rflags = u64::from(cr.EFlags);
    ctx.fault_host_pc = pc;
    ctx.fault_code = u64::from(rec.ExceptionCode as u32);
    ctx.fault_access = if rec.NumberParameters >= 1 { rec.ExceptionInformation[0] as u64 } else { 0 };
    ctx.fault_addr = if rec.NumberParameters >= 2 { rec.ExceptionInformation[1] as u64 } else { 0 };
    ctx.reason = crate::context::reason::FAULT;
    // Vector state stays live: the continue restores it from the record (the guest's values), and
    // the exit tail saves it.
    cr.Rsp = ctx.host_rsp;
    cr.Rip = ctx.exit_from_handler;
    cr.EFlags &= !(0x40000_u32 | 0x400_u32);
    cr.SegCs = 0x33;
    EXCEPTION_CONTINUE_EXECUTION
}
