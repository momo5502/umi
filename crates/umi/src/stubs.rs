//! Generated per-vCPU enter/exit stubs (proven in spikes S1-S3, S2c).
//!
//! `enter` (Win64 ABI on every host, no arguments) saves host nonvolatile state, swaps the TEB stack bounds (Windows),
//! restores guest XSAVE state, RFLAGS and GPRs, then jumps to `ctx.host_target`. `enter32` does
//! the same but far-jumps through `ctx.far_ptr` into compatibility mode. Cache code leaves through
//! `exit`, which saves the guest state and returns `ctx.reason` to the caller of `enter`. The VEH
//! continues at `exit_from_handler`, which has the GPRs and RFLAGS already captured.

use crate::context::*;
#[cfg(windows)]
use crate::host::TEB_STACK_FIELDS;
use iced_x86::code_asm::*;

pub struct Stubs {
    pub enter: u64,
    #[allow(dead_code)] // used once x86 guests land (P1 M2)
    pub enter32: u64,
    pub exit: u64,
    pub exit_from_handler: u64,
    /// 64-bit trampoline for resuming compat-mode code after a VEH continue (S3 c').
    #[allow(dead_code)] // used once x86 guests land (P1 M2)
    pub resume32: u64,
}

const XMM_AREA: i32 = 10 * 16 + 16;
const XMM_NV: [AsmRegisterXmm; 10] = [xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15];
#[cfg(target_os = "linux")]
const HOST_DS_SLOT: i32 = 166;
#[cfg(target_os = "linux")]
const HOST_ES_SLOT: i32 = 168;

pub(crate) fn gpr64(i: usize) -> AsmRegister64 {
    [rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15][i]
}

/// Absolute disp32 memory operand.
pub(crate) fn abs64(addr: u64) -> AsmMemoryOperand {
    debug_assert!(addr < 0x8000_0000);
    qword_ptr(addr)
}

/// The host's flat user data/stack selector.
fn host_ss() -> u16 {
    let v: u16;
    // SAFETY: reading a segment register has no side effects.
    unsafe { core::arch::asm!("mov {0:x}, ss", out(reg) v, options(nomem, nostack, preserves_flags)) };
    v
}

/// Far-jump into compatibility mode through the m16:32 pointer at `ptr`.
///
/// An interrupt from user mode leaves the kernel running with a null SS; if the kernel then returns
/// via SYSRET, AMD CPUs load the SS selector but keep its unusable hidden state. Compatibility-mode
/// code faults on its first stack access. Reloading SS refreshes the descriptor cache. Linux also
/// normally runs 64-bit code with null DS/ES, so load the same flat selector before entering
/// compatibility mode.
fn far_jmp_mem(a: &mut CodeAssembler, ptr: u64) {
    let mut ss_sel = a.create_label();
    let mut go = a.create_label();
    a.mov(ss, word_ptr(ss_sel)).unwrap();
    #[cfg(target_os = "linux")]
    {
        a.mov(ds, word_ptr(ss_sel)).unwrap();
        a.mov(es, word_ptr(ss_sel)).unwrap();
    }
    a.jmp(go).unwrap();
    a.set_label(&mut ss_sel).unwrap();
    a.dw(&[host_ss()]).unwrap();
    a.set_label(&mut go).unwrap();
    // jmp far m16:32: FF /5 with an absolute SIB disp32 operand.
    let mut b = vec![0xFF, 0x2C, 0x25];
    b.extend_from_slice(&(ptr as u32).to_le_bytes());
    a.db(&b).unwrap();
}

pub(crate) type Emit<'a> = &'a mut dyn FnMut(&mut CodeAssembler, &[CodeLabel]) -> (u64, Vec<u64>);

/// `xsaveopt`: the host supports XSAVEOPT (else the exit stub uses plain XSAVE).
pub fn build(ctx: u64, xsaveopt: bool, emit: Emit) -> Stubs {
    let c = |off: u64| abs64(ctx + off);

    let enter_body = || {
        let mut a = CodeAssembler::new(64).unwrap();
        for r in [rbx, rbp, rdi, rsi, r12, r13, r14, r15] {
            a.push(r).unwrap();
        }
        a.sub(rsp, XMM_AREA + 8).unwrap();
        for (i, x) in XMM_NV.iter().enumerate() {
            a.movdqu(xmmword_ptr(rsp + i as i32 * 16), *x).unwrap();
        }
        a.stmxcsr(dword_ptr(rsp + 160)).unwrap();
        a.fnstcw(word_ptr(rsp + 164)).unwrap();
        #[cfg(target_os = "linux")]
        {
            a.mov(ax, ds).unwrap();
            a.mov(word_ptr(rsp + HOST_DS_SLOT), ax).unwrap();
            a.mov(ax, es).unwrap();
            a.mov(word_ptr(rsp + HOST_ES_SLOT), ax).unwrap();
        }
        a.mov(c(OFF_HOST_RSP), rsp).unwrap();
        // TEB stack bounds (Windows): always save the host's; install the guest's when configured.
        #[cfg(windows)]
        {
            let mut no_swap = a.create_label();
            for (i, &f) in TEB_STACK_FIELDS.iter().enumerate() {
                a.mov(rax, qword_ptr(f).gs()).unwrap();
                a.mov(c(OFF_HOST_STACK_BOUNDS + i as u64 * 8), rax).unwrap();
            }
            a.cmp(c(OFF_GUEST_STACK_BOUNDS), 0).unwrap();
            a.je(no_swap).unwrap();
            for (i, &f) in TEB_STACK_FIELDS.iter().enumerate() {
                a.mov(rax, c(OFF_GUEST_STACK_BOUNDS + i as u64 * 8)).unwrap();
                a.mov(qword_ptr(f).gs(), rax).unwrap();
            }
            a.set_label(&mut no_swap).unwrap();
        }
        a.mov(eax, dword_ptr(ctx + OFF_XSAVE_MASK)).unwrap();
        a.mov(edx, dword_ptr(ctx + OFF_XSAVE_MASK + 4)).unwrap();
        a.xrstor64(ptr(ctx + OFF_XSAVE)).unwrap();
        a.push(c(OFF_RFLAGS)).unwrap();
        a.popfq().unwrap();
        for i in (0..16).filter(|&i| i != 4) {
            a.mov(gpr64(i), c(OFF_GPR + i as u64 * 8)).unwrap();
        }
        a.mov(rsp, c(OFF_GPR + 4 * 8)).unwrap();
        a
    };
    let mut a = enter_body();
    a.jmp(c(OFF_HOST_TARGET)).unwrap();
    let enter = emit(&mut a, &[]).0;
    let mut a = enter_body();
    far_jmp_mem(&mut a, ctx + OFF_FAR_PTR);
    let enter32 = emit(&mut a, &[]).0;

    let mut a = CodeAssembler::new(64).unwrap();
    for i in 0..16 {
        a.mov(c(OFF_GPR + i as u64 * 8), gpr64(i)).unwrap();
    }
    a.mov(rsp, c(OFF_HOST_RSP)).unwrap();
    a.pushfq().unwrap();
    a.pop(c(OFF_RFLAGS)).unwrap();
    let mut tail = a.create_label();
    a.jmp(tail).unwrap();
    let mut efh = a.create_label();
    a.set_label(&mut efh).unwrap();
    a.mov(rsp, c(OFF_HOST_RSP)).unwrap();
    a.set_label(&mut tail).unwrap();
    // Clear guest-controlled host-affecting flags (AC bit 18, DF bit 10) before touching host
    // stack/XSAVE state or returning into Rust/C++ host code.
    a.pushfq().unwrap();
    a.and(qword_ptr(rsp), !(0x40000_i32 | 0x400_i32)).unwrap();
    a.popfq().unwrap();
    a.mov(eax, dword_ptr(ctx + OFF_XSAVE_MASK)).unwrap();
    a.mov(edx, dword_ptr(ctx + OFF_XSAVE_MASK + 4)).unwrap();
    if xsaveopt {
        a.xsaveopt64(ptr(ctx + OFF_XSAVE)).unwrap();
    } else {
        a.xsave64(ptr(ctx + OFF_XSAVE)).unwrap();
    }
    #[cfg(windows)]
    for (i, &f) in TEB_STACK_FIELDS.iter().enumerate() {
        a.mov(rax, c(OFF_HOST_STACK_BOUNDS + i as u64 * 8)).unwrap();
        a.mov(qword_ptr(f).gs(), rax).unwrap();
    }
    #[cfg(target_os = "linux")]
    {
        a.mov(ax, word_ptr(rsp + HOST_DS_SLOT)).unwrap();
        a.mov(ds, ax).unwrap();
        a.mov(ax, word_ptr(rsp + HOST_ES_SLOT)).unwrap();
        a.mov(es, ax).unwrap();
    }
    a.ldmxcsr(dword_ptr(rsp + 160)).unwrap();
    a.fldcw(word_ptr(rsp + 164)).unwrap();
    for (i, x) in XMM_NV.iter().enumerate() {
        a.movdqu(*x, xmmword_ptr(rsp + i as i32 * 16)).unwrap();
    }
    a.add(rsp, XMM_AREA + 8).unwrap();
    for r in [r15, r14, r13, r12, rsi, rdi, rbp, rbx] {
        a.pop(r).unwrap();
    }
    a.cld().unwrap();
    a.mov(rax, c(OFF_REASON)).unwrap();
    a.ret().unwrap();
    let (exit, l) = emit(&mut a, &[efh]);

    let mut a = CodeAssembler::new(64).unwrap();
    far_jmp_mem(&mut a, ctx + OFF_FAR_PTR);
    let resume32 = emit(&mut a, &[]).0;

    Stubs { enter, enter32, exit, exit_from_handler: l[0], resume32 }
}
