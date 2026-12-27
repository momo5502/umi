//! Fault capture for translated code (Linux signals), the counterpart of the Windows VEH handler:
//! it copies the interrupted registers into the vCPU's context block and continues at the vCPU's
//! `exit_from_handler` stub on the host stack. Faults are reported with the NTSTATUS-style codes
//! the engine decodes on every host.
//!
//! Handlers run on a per-thread alternate stack, so a fault is reported even when the guest's stack
//! pointer addresses memory it cannot write.

use crate::context::Context;
use core::cell::Cell;
use std::sync::Once;

thread_local! {
    /// The context block of the vCPU currently running on this thread, or null.
    static CURRENT: Cell<*mut Context> = const { Cell::new(core::ptr::null_mut()) };
    static ALT_STACK: Cell<bool> = const { Cell::new(false) };
}

pub struct CurrentGuard(*mut Context);

/// Marks `ctx` as running on this thread until the guard drops.
pub fn enter(ctx: *mut Context) -> CurrentGuard {
    install_alt_stack();
    let prev = CURRENT.with(|c| c.replace(ctx));
    CurrentGuard(prev)
}

impl Drop for CurrentGuard {
    fn drop(&mut self) {
        CURRENT.with(|c| c.set(self.0));
    }
}

const ALT_STACK_SIZE: usize = 256 << 10;

/// The handler must not run on the guest's stack: give this thread its own (kept for its lifetime).
fn install_alt_stack() {
    if ALT_STACK.with(|s| s.replace(true)) {
        return;
    }
    // SAFETY: a fresh private mapping handed to the kernel as this thread's signal stack.
    unsafe {
        let mem = libc::mmap(
            core::ptr::null_mut(),
            ALT_STACK_SIZE,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
            -1,
            0,
        );
        assert_ne!(mem, libc::MAP_FAILED, "no signal stack");
        let stack = libc::stack_t { ss_sp: mem, ss_flags: 0, ss_size: ALT_STACK_SIZE };
        assert_eq!(libc::sigaltstack(&stack, core::ptr::null_mut()), 0, "sigaltstack failed");
    }
}

const SIGNALS: [libc::c_int; 5] = [libc::SIGSEGV, libc::SIGBUS, libc::SIGILL, libc::SIGFPE, libc::SIGTRAP];

static mut PREVIOUS: [core::mem::MaybeUninit<libc::sigaction>; 5] = [const { core::mem::MaybeUninit::uninit() }; 5];

static INSTALL: Once = Once::new();

pub fn install() {
    INSTALL.call_once(|| {
        for (i, &sig) in SIGNALS.iter().enumerate() {
            // SAFETY: process-wide handlers, installed once; the previous ones are kept to chain to.
            unsafe {
                let mut action: libc::sigaction = core::mem::zeroed();
                action.sa_sigaction = handler as *const () as usize;
                action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                libc::sigfillset(&mut action.sa_mask);
                let previous = (*core::ptr::addr_of_mut!(PREVIOUS))[i].as_mut_ptr();
                assert_eq!(libc::sigaction(sig, &action, previous), 0, "sigaction failed");
            }
        }
    });
}

/// Hand a signal that isn't ours to whoever had it before.
unsafe fn chain(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    let Some(i) = SIGNALS.iter().position(|&s| s == sig) else { return };
    let previous = unsafe { (*core::ptr::addr_of!(PREVIOUS))[i].assume_init_ref() };
    let h = previous.sa_sigaction;
    if h == libc::SIG_IGN {
        return;
    }
    if h == libc::SIG_DFL {
        // Re-raise with the default disposition: the faulting instruction runs again and kills us.
        unsafe { libc::signal(sig, libc::SIG_DFL) };
        return;
    }
    if previous.sa_flags & libc::SA_SIGINFO != 0 {
        let f: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) = unsafe { core::mem::transmute(h) };
        f(sig, info, uc);
    } else {
        let f: extern "C" fn(libc::c_int) = unsafe { core::mem::transmute(h) };
        f(sig);
    }
}

// x86 exception vectors (REG_TRAPNO).
const DE: i64 = 0;
const DB: i64 = 1;
const BP: i64 = 3;
const OF: i64 = 4;
const UD: i64 = 6;
const GP: i64 = 13;
const PF: i64 = 14;
const MF: i64 = 16;
const AC: i64 = 17;
const XM: i64 = 19;

const STATUS_ACCESS_VIOLATION: u64 = 0xC000_0005;
const STATUS_INTEGER_DIVIDE_BY_ZERO: u64 = 0xC000_0094;
const STATUS_INTEGER_OVERFLOW: u64 = 0xC000_0095;
const STATUS_ILLEGAL_INSTRUCTION: u64 = 0xC000_001D;
const STATUS_PRIVILEGED_INSTRUCTION: u64 = 0xC000_0096;
const STATUS_FLOAT_INVALID_OPERATION: u64 = 0xC000_0090;
const STATUS_FLOAT_MULTIPLE_TRAPS: u64 = 0xC000_02B5;
const STATUS_DATATYPE_MISALIGNMENT: u64 = 0x8000_0002;
const STATUS_BREAKPOINT: u64 = 0x8000_0003;
const STATUS_SINGLE_STEP: u64 = 0x8000_0004;

/// Whether the instruction at `pc` (verbatim guest code in the cache) is one user mode may not run:
/// those raise #GP, which Windows reports as a privileged instruction rather than an access fault.
unsafe fn is_privileged(pc: u64) -> bool {
    let b = unsafe { core::slice::from_raw_parts(pc as *const u8, 3) };
    match b[0] {
        0xF4 | 0xFA | 0xFB | 0xE4..=0xE7 | 0xEC..=0xEF | 0x6C..=0x6F => true,
        0x0F => matches!(b[1], 0x00 | 0x06 | 0x07 | 0x08 | 0x09 | 0x20..=0x23 | 0x30 | 0x32 | 0x35)
            || (b[1] == 0x01 && !matches!(b[2], 0xD0 | 0xD5 | 0xD6 | 0xF9 | 0xEE | 0xEF)),
        _ => false,
    }
}

// Signal entry can retain guest AC; clear live flags before any Rust prologue or handler code.
#[unsafe(naked)]
unsafe extern "C" fn handler(_sig: libc::c_int, _info: *mut libc::siginfo_t, _uc: *mut libc::c_void) {
    core::arch::naked_asm!(
        "pushfq",
        "and qword ptr [rsp], {mask}",
        "popfq",
        "jmp {body}",
        mask = const !(0x40000_i32 | 0x400_i32),
        body = sym handle_exception,
    );
}

unsafe extern "C" fn handle_exception(sig: libc::c_int, info: *mut libc::siginfo_t, uc: *mut libc::c_void) {
    let ctx = CURRENT.with(|c| c.get());
    let uc = uc as *mut libc::ucontext_t;
    // SAFETY: the kernel's frame for this signal.
    let g = unsafe { &mut (*uc).uc_mcontext.gregs };
    let pc = g[libc::REG_RIP as usize] as u64;
    let ours = !ctx.is_null() && {
        // SAFETY: published by `enter` for this thread.
        let c = unsafe { &*ctx };
        let n = c.cache_count as usize;
        c.cache_ranges[..n].iter().any(|&[lo, hi]| pc >= lo && pc < hi)
    };
    if !ours {
        unsafe { chain(sig, info, uc.cast()) };
        return;
    }
    // SAFETY: as above, and `ours` checked it is non-null.
    let ctx = unsafe { &mut *ctx };
    let trap = g[libc::REG_TRAPNO as usize];
    let error = g[libc::REG_ERR as usize];
    // SAFETY: si_addr is valid for the fault signals.
    let addr = unsafe { (*info).si_addr() } as u64;
    let (code, access, fault_addr) = match trap {
        PF => (STATUS_ACCESS_VIOLATION, if error & 0x10 != 0 { 8 } else if error & 0x2 != 0 { 1 } else { 0 }, addr),
        GP if unsafe { is_privileged(pc) } => (STATUS_PRIVILEGED_INSTRUCTION, 0, 0),
        GP => (STATUS_ACCESS_VIOLATION, 0, u64::MAX),
        DE => (STATUS_INTEGER_DIVIDE_BY_ZERO, 0, 0),
        OF => (STATUS_INTEGER_OVERFLOW, 0, 0),
        UD => (STATUS_ILLEGAL_INSTRUCTION, 0, 0),
        MF => (STATUS_FLOAT_INVALID_OPERATION, 0, 0),
        XM => (STATUS_FLOAT_MULTIPLE_TRAPS, 0, 0),
        AC => (STATUS_DATATYPE_MISALIGNMENT, 0, addr),
        BP => (STATUS_BREAKPOINT, 0, 0),
        DB => (STATUS_SINGLE_STEP, 0, 0),
        _ if sig == libc::SIGILL => (STATUS_ILLEGAL_INSTRUCTION, 0, 0),
        _ => (STATUS_ACCESS_VIOLATION, 0, addr),
    };
    use libc::{REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15, REG_R8, REG_R9, REG_RAX, REG_RBP, REG_RBX, REG_RCX, REG_RDI, REG_RDX, REG_RSI, REG_RSP};
    let r = |i: libc::c_int| g[i as usize] as u64;
    ctx.state.gpr = [
        r(REG_RAX),
        r(REG_RCX),
        r(REG_RDX),
        r(REG_RBX),
        r(REG_RSP),
        r(REG_RBP),
        r(REG_RSI),
        r(REG_RDI),
        r(REG_R8),
        r(REG_R9),
        r(REG_R10),
        r(REG_R11),
        r(REG_R12),
        r(REG_R13),
        r(REG_R14),
        r(REG_R15),
    ];
    ctx.state.rflags = r(libc::REG_EFL);
    ctx.fault_host_pc = pc;
    ctx.fault_code = code;
    ctx.fault_access = access;
    ctx.fault_addr = fault_addr;
    ctx.reason = crate::context::reason::FAULT;
    // Vector state stays live: sigreturn restores it from the frame (the guest's values), and the
    // exit tail saves it. Return in 64-bit mode, whatever mode the guest ran in.
    g[REG_RSP as usize] = ctx.host_rsp as i64;
    g[libc::REG_RIP as usize] = ctx.exit_from_handler as i64;
    g[libc::REG_EFL as usize] &= !(0x40000_i64 | 0x400_i64);
    let csgsfs = g[libc::REG_CSGSFS as usize] as u64;
    g[libc::REG_CSGSFS as usize] = ((csgsfs & !0xFFFF) | 0x33) as i64;
}
