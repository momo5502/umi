//! S2b/S2c: the S2 coverage gaps.
//!  1. A fault exit preserves full extended state: YMM upper halves, x87 FCW and MXCSR.
//!  2. Repaired-fault retry: the host fixes the page protection and re-executes the faulting
//!     instruction (fault semantics, not trap semantics).
//!  3. Host nonvolatile registers (RBX, RBP, RDI, RSI, R12-R15, XMM6-15) carry canaries across
//!     enter → guest clobbers everything → fault → exit.
//!  4. TEB stack-bounds swap: a fault with guest RSP 136 bytes above a guard page reaches the VEH,
//!     and the host TEB bounds are restored afterwards.

use crate::rt::*;
use core::sync::atomic::{AtomicU64, Ordering};
use iced_x86::code_asm::*;
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, RemoveVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows_sys::Win32::System::Memory::{
    VirtualAlloc, VirtualFree, VirtualProtect, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_GUARD, PAGE_NOACCESS, PAGE_READWRITE,
};

static CACHE_LO: AtomicU64 = AtomicU64::new(0);
static CACHE_HI: AtomicU64 = AtomicU64::new(0);
static CTX: AtomicU64 = AtomicU64::new(0);
static EXIT_FROM_HANDLER: AtomicU64 = AtomicU64::new(0);
static HANDLER_RSP: AtomicU64 = AtomicU64::new(0);

unsafe extern "system" fn veh(info: *mut EXCEPTION_POINTERS) -> i32 {
    let rec = &*(*info).ExceptionRecord;
    let cr = &mut *(*info).ContextRecord;
    let pc = cr.Rip;
    if pc < CACHE_LO.load(Ordering::Acquire) || pc >= CACHE_HI.load(Ordering::Acquire) {
        return 0;
    }
    // Approximates the handler's own stack position (the kernel put the frame below guest RSP).
    let probe = 0u8;
    HANDLER_RSP.store(&probe as *const u8 as u64, Ordering::Release);
    let ctx = &mut *(CTX.load(Ordering::Acquire) as *mut Context);
    ctx.gpr = [
        cr.Rax, cr.Rcx, cr.Rdx, cr.Rbx, cr.Rsp, cr.Rbp, cr.Rsi, cr.Rdi, cr.R8, cr.R9, cr.R10, cr.R11, cr.R12, cr.R13, cr.R14,
        cr.R15,
    ];
    ctx.rflags = u64::from(cr.EFlags);
    ctx.fault_pc = pc;
    ctx.fault_addr = if rec.NumberParameters >= 2 { rec.ExceptionInformation[1] as u64 } else { 0 };
    ctx.reason = 0x100 | (rec.ExceptionCode as u32 as u64) << 16;
    cr.Rsp = ctx.host_rsp;
    cr.Rip = EXIT_FROM_HANDLER.load(Ordering::Acquire);
    -1
}

fn report(name: &str, pass: bool, detail: String) -> bool {
    println!("  {name:<34} {}  {detail}", if pass { "PASS" } else { "FAIL" });
    pass
}

/// Generated Win64 function: loads canaries into every host nonvolatile register, calls `enter`, then
/// returns a bitmask of nonvolatile registers whose canary changed (0 = all preserved). The real
/// nonvolatiles are saved and restored around the test.
fn build_canary_caller(mem: &mut LowMem, enter: u64, scratch: u64) -> u64 {
    let gprs = [rbx, rbp, rdi, rsi, r12, r13, r14, r15];
    let xmms = [xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15];
    let canary = |i: u64| 0xC0DE_0000_0000_0000u64 | (i << 8) | 0x5A;
    let mut a = CodeAssembler::new(64).unwrap();
    for r in gprs {
        a.push(r).unwrap();
    }
    a.sub(rsp, 10 * 16 + 8).unwrap();
    for (i, x) in xmms.iter().enumerate() {
        a.movdqu(xmmword_ptr(rsp + i as i32 * 16), *x).unwrap();
    }
    // Load canaries. XMM canaries go through the scratch area.
    for (i, r) in gprs.iter().enumerate() {
        a.mov(*r, canary(i as u64)).unwrap();
    }
    for (i, x) in xmms.iter().enumerate() {
        a.mov(rax, canary(100 + i as u64)).unwrap();
        a.mov(qword_ptr(scratch + i as u64 * 16), rax).unwrap();
        a.mov(qword_ptr(scratch + i as u64 * 16 + 8), rax).unwrap();
        a.movdqu(*x, xmmword_ptr(scratch + i as u64 * 16)).unwrap();
    }
    a.sub(rsp, 32).unwrap(); // shadow space
    a.mov(rax, enter).unwrap();
    a.call(rax).unwrap();
    a.add(rsp, 32).unwrap();
    // Build the mismatch mask in rax: bit i for GPR i, bit 8+i for XMM i.
    a.xor(eax, eax).unwrap();
    for (i, r) in gprs.iter().enumerate() {
        let mut same = a.create_label();
        a.mov(rcx, canary(i as u64)).unwrap();
        a.cmp(*r, rcx).unwrap();
        a.je(same).unwrap();
        a.or(rax, 1i32 << i).unwrap();
        a.set_label(&mut same).unwrap();
        a.nop().unwrap();
    }
    for (i, x) in xmms.iter().enumerate() {
        let mut same = a.create_label();
        a.movdqu(xmmword_ptr(scratch + 0x100), *x).unwrap();
        a.mov(rcx, canary(100 + i as u64)).unwrap();
        a.cmp(qword_ptr(scratch + 0x100), rcx).unwrap();
        a.jne(same).unwrap(); // mismatch path below sets the bit
        a.cmp(qword_ptr(scratch + 0x108), rcx).unwrap();
        let mut ok = a.create_label();
        a.je(ok).unwrap();
        a.set_label(&mut same).unwrap();
        a.or(rax, 1i32 << (8 + i)).unwrap();
        a.set_label(&mut ok).unwrap();
        a.nop().unwrap();
    }
    for (i, x) in xmms.iter().enumerate() {
        a.movdqu(*x, xmmword_ptr(rsp + i as i32 * 16)).unwrap();
    }
    a.add(rsp, 10 * 16 + 8).unwrap();
    for r in gprs.iter().rev() {
        a.pop(*r).unwrap();
    }
    a.ret().unwrap();
    mem.emit(&mut a)
}

pub fn run() -> bool {
    let caps = umi::host::detect();
    let mut mem = LowMem::new(1 << 20);
    let ctx = new_context(&mut mem, caps.xcr0);
    let ctx_addr = ctx as *mut Context as u64;
    let stubs = build_stubs_opts(&mut mem, ctx_addr, true, true);
    let scratch = mem.alloc(0x200, 64);
    let stack = mem.alloc(64 * 1024, 64) + 64 * 1024 - 0x100;
    CACHE_LO.store(mem.base, Ordering::Release);
    CACHE_HI.store(mem.base + mem.size as u64, Ordering::Release);
    CTX.store(ctx_addr, Ordering::Release);
    EXIT_FROM_HANDLER.store(stubs.exit_from_handler, Ordering::Release);
    let handle = unsafe { AddVectoredExceptionHandler(1, Some(veh)) };
    let mut ok = true;

    // Default guest TEB bounds = the low test stack (used by tests 1-3).
    let set_bounds = |ctx: &mut Context, base: u64, limit: u64, dealloc: u64| {
        ctx.scratch[1] = base;
        ctx.scratch[2] = limit;
        ctx.scratch[3] = dealloc;
    };
    let teb = |f: u64| -> u64 {
        let v: u64;
        unsafe { core::arch::asm!("mov {}, gs:[{}]", out(reg) v, in(reg) f) };
        v
    };
    let host_bounds: Vec<u64> = TEB_STACK_FIELDS.iter().map(|&f| teb(f)).collect();
    set_bounds(ctx, stack + 0x100, stack + 0x100 - 64 * 1024, stack + 0x100 - 64 * 1024);

    // A page the guest faults on: PAGE_NOACCESS, repaired by the host for test 2.
    let page = unsafe { VirtualAlloc(core::ptr::null(), 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_NOACCESS) } as u64;
    assert!(page != 0 && page < 0x8000_0000_0000);

    // Guest block: ymm2.hi += 1 via vpaddq, then load [r13] (faults), then add r14,[r13], exit(9).
    let mut a = CodeAssembler::new(64).unwrap();
    let mut fl = a.create_label();
    a.vpcmpeqd(ymm1, ymm1, ymm1).unwrap();
    a.vpsubq(ymm2, ymm2, ymm1).unwrap(); // every lane of ymm2 += 1
    // Clobber every host-nonvolatile register the guest can touch.
    for r in [rbx, rbp, rdi, rsi, r12, r15] {
        a.mov(r, 0x6666_6666i64).unwrap();
    }
    for x in [xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15] {
        a.pxor(x, x).unwrap();
    }
    a.set_label(&mut fl).unwrap();
    a.mov(r14, qword_ptr(r13)).unwrap();
    a.mov(abs(ctx_addr + OFF_REASON), 9).unwrap();
    a.jmp(stubs.exit).unwrap();
    let (blk, l) = mem.emit_labels(&mut a, &[fl]);
    let fault_ip = l[0];

    // Guest extended state: FCW 0x027F (53-bit precision), MXCSR 0x9FC0 (FTZ|DAZ, all masked),
    // and YMM2 = 0x1000 in every 64-bit lane (legacy XMM2 at 160+32, YMM_Hi128 of YMM2 at 576+32).
    ctx.xsave[0..2].copy_from_slice(&0x027Fu16.to_le_bytes());
    ctx.xsave[24..28].copy_from_slice(&0x9FC0u32.to_le_bytes());
    for lane in 0..2 {
        ctx.xsave[192 + lane * 8..200 + lane * 8].copy_from_slice(&0x1000u64.to_le_bytes());
        ctx.xsave[608 + lane * 8..616 + lane * 8].copy_from_slice(&0x1000u64.to_le_bytes());
    }
    ctx.xsave[512] |= 0b111; // XSTATE_BV: x87 | SSE | AVX
    ctx.rip = blk;
    ctx.gpr[4] = stack;
    ctx.gpr[13] = page;

    let canary_call = build_canary_caller(&mut mem, stubs.enter, scratch);
    let f: extern "win64" fn() -> u64 = unsafe { core::mem::transmute(canary_call as usize) };
    let mask = f();
    let reason = ctx.reason;

    // 1. Extended state at the fault.
    let q = |o: usize| u64::from_le_bytes(ctx.xsave[o..o + 8].try_into().unwrap());
    let fcw = u16::from_le_bytes(ctx.xsave[0..2].try_into().unwrap());
    let mxcsr = u32::from_le_bytes(ctx.xsave[24..28].try_into().unwrap());
    let lo_ok = q(192) == 0x1001 && q(200) == 0x1001;
    let hi_ok = q(608) == 0x1001 && q(616) == 0x1001;
    ok &= report(
        "1) YMM hi/lo + FCW + MXCSR at fault",
        reason == 0x100 | 0xC000_0005u64 << 16 && lo_ok && hi_ok && fcw == 0x027F && mxcsr == 0x9FC0,
        format!("ymm2 lo={lo_ok} hi={hi_ok} fcw={fcw:#x} mxcsr={mxcsr:#x}"),
    );
    // 3. Host canaries.
    ok &= report("3) host nonvolatile canaries", mask == 0, format!("mismatch mask={mask:#x}"));

    // 2. Repair and retry the same instruction.
    unsafe {
        let mut old = 0;
        VirtualProtect(page as *const _, 0x1000, PAGE_READWRITE, &mut old);
        *(page as *mut u64) = 0x4242;
    }
    ctx.rip = ctx.fault_pc;
    let r = call_enter(&stubs);
    ok &= report(
        "2) repaired-fault retry",
        ctx.fault_pc == fault_ip && r == 9 && ctx.gpr[14] == 0x4242 && q(192) == 0x1001,
        format!("reason={r} r14={:#x}", ctx.gpr[14]),
    );

    // 4. Guard-adjacent guest stack with TEB bounds swapped.
    unsafe {
        const RES: usize = 1 << 20;
        const COMMIT: usize = 64 << 10;
        let base = VirtualAlloc(core::ptr::null(), RES, MEM_RESERVE, PAGE_READWRITE) as u64;
        let top = base + RES as u64;
        let commit_lo = top - COMMIT as u64;
        VirtualAlloc(commit_lo as *const _, COMMIT, MEM_COMMIT, PAGE_READWRITE);
        let mut old = 0;
        VirtualProtect(commit_lo as *const _, 0x1000, PAGE_READWRITE | PAGE_GUARD, &mut old);
        set_bounds(ctx, top, commit_lo + 0x1000, base);
        let mut a = CodeAssembler::new(64).unwrap();
        a.int3().unwrap();
        let blk = mem.emit(&mut a);
        ctx.rip = blk;
        ctx.gpr[4] = commit_lo + 0x1000 + 136;
        let r = call_enter(&stubs);
        let restored: Vec<u64> = TEB_STACK_FIELDS.iter().map(|&f| teb(f)).collect();
        let hrsp = HANDLER_RSP.load(Ordering::Acquire);
        ok &= report(
            "4) fault 136B above guard (TEB swap)",
            r == 0x100 | 0x8000_0003u64 << 16 && restored == host_bounds,
            format!("reason={r:#x} host TEB bounds restored={} handler ran below guest RSP={}", restored == host_bounds, hrsp < ctx.gpr[4]),
        );
        VirtualFree(base as *mut _, 0, MEM_RELEASE);
    }

    unsafe {
        RemoveVectoredExceptionHandler(handle);
        VirtualFree(page as *mut _, 0, MEM_RELEASE);
    }
    ok
}
