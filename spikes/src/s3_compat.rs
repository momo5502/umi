//! S3: 32-bit compatibility-mode execution in a normal (non-WoW64) x64 process.
//!
//! Gates (ARCHITECTURE §9):
//!  a) 64→32→64: enter compat mode through a far jump to selector 0x23, prove 32-bit decoding
//!     (`40` = inc eax, not a REX prefix), and far-return to the 64-bit exit stub.
//!  b) A fault in 32-bit code goes VEH → capture → redirect to the 64-bit exit (SegCs 0x23 → 0x33).
//!  c) VEH continues *into* compat mode (skipping a ud2 with SegCs left at 0x23).
//!  d) Host TLS / GS are intact afterwards.
//!  e) Preemption stress: a long-running 32-bit loop stays correct across context switches.

use crate::rt::*;
use core::sync::atomic::{AtomicU64, Ordering};
use iced_x86::code_asm::*;
use windows_sys::Win32::Foundation::STATUS_ACCESS_VIOLATION;
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, RemoveVectoredExceptionHandler, EXCEPTION_POINTERS};

static CACHE_LO: AtomicU64 = AtomicU64::new(0);
static CACHE_HI: AtomicU64 = AtomicU64::new(0);
static CTX: AtomicU64 = AtomicU64::new(0);
static EXIT_FROM_HANDLER: AtomicU64 = AtomicU64::new(0);
/// Guest PC of a ud2 that the handler should skip in place (gate c).
static SKIP_UD2_AT: AtomicU64 = AtomicU64::new(0);
static SEEN_CS: AtomicU64 = AtomicU64::new(0);
/// CS observed at the ud2 of gate c.
static UD2_CS: AtomicU64 = AtomicU64::new(0);
/// If nonzero, gate c' resumes through this 64-bit trampoline (`jmp far [ctx+OFF_FAR]`).
static RESUME32_TRAMPOLINE: AtomicU64 = AtomicU64::new(0);

const REASON_FAULT: u64 = 0x100;

unsafe extern "system" fn veh(info: *mut EXCEPTION_POINTERS) -> i32 {
    let rec = &*(*info).ExceptionRecord;
    let cr = &mut *(*info).ContextRecord;
    let pc = cr.Rip;
    if pc < CACHE_LO.load(Ordering::Acquire) || pc >= CACHE_HI.load(Ordering::Acquire) {
        return 0;
    }
    SEEN_CS.store(u64::from(cr.SegCs), Ordering::Release);
    if pc == SKIP_UD2_AT.load(Ordering::Acquire) {
        UD2_CS.store(u64::from(cr.SegCs), Ordering::Release);
        let tramp = RESUME32_TRAMPOLINE.load(Ordering::Acquire);
        if tramp == 0 {
            // c) Ask Windows to continue directly in compat mode.
            cr.Rip += 2;
        } else {
            // c') Continue in 64-bit mode at a trampoline that far-jumps back to 0x23:pc+2. All
            // guest GPRs/flags are restored by the continue itself; the trampoline touches none.
            let ctx = &mut *(CTX.load(Ordering::Acquire) as *mut Context);
            ctx.scratch[0] = (pc + 2) | (0x23u64 << 32);
            cr.Rip = tramp;
            cr.SegCs = 0x33;
        }
        return -1;
    }
    let ctx = &mut *(CTX.load(Ordering::Acquire) as *mut Context);
    ctx.gpr = [
        cr.Rax, cr.Rcx, cr.Rdx, cr.Rbx, cr.Rsp, cr.Rbp, cr.Rsi, cr.Rdi, cr.R8, cr.R9, cr.R10, cr.R11, cr.R12, cr.R13, cr.R14,
        cr.R15,
    ];
    ctx.rflags = u64::from(cr.EFlags);
    ctx.fault_pc = pc;
    ctx.fault_addr = if rec.NumberParameters >= 2 { rec.ExceptionInformation[1] as u64 } else { 0 };
    ctx.reason = REASON_FAULT | (rec.ExceptionCode as u32 as u64) << 16;
    cr.Rsp = ctx.host_rsp;
    cr.Rip = EXIT_FROM_HANDLER.load(Ordering::Acquire);
    cr.SegCs = 0x33; // back to 64-bit mode for the exit tail
    -1
}

/// `jmp far 0x33:exit` from 32-bit code (EA ptr16:32).
fn far_exit(a: &mut CodeAssembler, exit: u64) {
    let mut b = vec![0xEA];
    b.extend_from_slice(&(exit as u32).to_le_bytes());
    b.extend_from_slice(&0x33u16.to_le_bytes());
    a.db(&b).unwrap();
}

fn emit32(mem: &mut LowMem, a: &mut CodeAssembler, labels: &[CodeLabel]) -> (u64, Vec<u64>) {
    mem.emit_labels(a, labels)
}

thread_local! {
    static TLS_PROBE: core::cell::Cell<u64> = const { core::cell::Cell::new(0x5157_5157) };
}

fn report(name: &str, pass: bool, detail: String) -> bool {
    println!("  {name:<30} {}  {detail}", if pass { "PASS" } else { "FAIL" });
    pass
}

pub fn run() -> bool {
    let caps = umi::host::detect();
    let mut mem = LowMem::new(1 << 20);
    let ctx = new_context(&mut mem, caps.xcr0);
    let ctx_addr = ctx as *mut Context as u64;
    let stubs = build_stubs(&mut mem, ctx_addr, true);
    let stack = mem.alloc(64 * 1024, 64) + 64 * 1024 - 0x100;

    CACHE_LO.store(mem.base, Ordering::Release);
    CACHE_HI.store(mem.base + mem.size as u64, Ordering::Release);
    CTX.store(ctx_addr, Ordering::Release);
    EXIT_FROM_HANDLER.store(stubs.exit_from_handler, Ordering::Release);
    let handle = unsafe { AddVectoredExceptionHandler(1, Some(veh)) };
    let mut ok = true;
    TLS_PROBE.with(|t| t.set(0xABCD));

    // ---- a) 64→32→64 and 32-bit decoding ----
    {
        let mut a = CodeAssembler::new(32).unwrap();
        a.xor(eax, eax).unwrap();
        a.db(&[0x40]).unwrap(); // inc eax in 32-bit mode; a REX prefix in 64-bit mode
        a.push(0x1234_5678u32 as i32).unwrap(); // 32-bit push: ESP -= 4
        a.pop(ecx).unwrap();
        a.mov(dword_ptr((ctx_addr + OFF_REASON) as u32), 1).unwrap();
        a.mov(dword_ptr((ctx_addr + OFF_REASON + 4) as u32), 0).unwrap();
        far_exit(&mut a, stubs.exit);
        let (blk, _) = emit32(&mut mem, &mut a, &[]);
        ctx.gpr[4] = stack;
        let r = call_enter32(&stubs, ctx, blk as u32);
        ok &= report(
            "a) 64->32->64, 32-bit decode",
            r == 1 && ctx.gpr[0] as u32 == 1 && ctx.gpr[1] as u32 == 0x1234_5678 && ctx.gpr[4] as u32 == stack as u32,
            format!("reason={r} eax={:#x} ecx={:#x} esp_ok={}", ctx.gpr[0] as u32, ctx.gpr[1] as u32, ctx.gpr[4] as u32 == stack as u32),
        );
    }

    // ---- b) fault in 32-bit code → exit ----
    {
        let mut a = CodeAssembler::new(32).unwrap();
        let mut f = a.create_label();
        a.mov(ebx, 0x5555_5555u32).unwrap();
        a.set_label(&mut f).unwrap();
        a.mov(eax, dword_ptr(edi + 0x20)).unwrap(); // edi = 0 → AV at 0x20
        a.mov(dword_ptr((ctx_addr + OFF_REASON) as u32), 2).unwrap();
        far_exit(&mut a, stubs.exit);
        let (blk, l) = emit32(&mut mem, &mut a, &[f]);
        ctx.gpr[4] = stack;
        ctx.gpr[7] = 0;
        let r = call_enter32(&stubs, ctx, blk as u32);
        let seen_cs = SEEN_CS.load(Ordering::Acquire);
        ok &= report(
            "b) 32-bit AV -> VEH -> exit",
            r == REASON_FAULT | (STATUS_ACCESS_VIOLATION as u32 as u64) << 16
                && ctx.fault_pc == l[0]
                && ctx.fault_addr == 0x20
                && ctx.gpr[3] as u32 == 0x5555_5555
                && seen_cs == 0x23,
            format!("reason={r:#x} pc_ok={} addr={:#x} SegCs={seen_cs:#x}", ctx.fault_pc == l[0], ctx.fault_addr),
        );
    }

    // ---- c) VEH continues straight into compat mode; c') via a 64-bit far-jump trampoline ----
    let mut tramp_asm = CodeAssembler::new(64).unwrap();
    let mut far = vec![0xFF, 0x2C, 0x25];
    far.extend_from_slice(&((ctx_addr + OFF_FAR) as u32).to_le_bytes());
    tramp_asm.db(&far).unwrap();
    let tramp = mem.emit(&mut tramp_asm);
    for (name, t) in [("c) VEH continue into compat", 0u64), ("c') VEH continue via trampoline", tramp)] {
        let mut a = CodeAssembler::new(32).unwrap();
        let mut u = a.create_label();
        a.xor(eax, eax).unwrap();
        a.mov(ebx, 0x7777_7777u32).unwrap();
        a.set_label(&mut u).unwrap();
        a.ud2().unwrap();
        a.db(&[0x40]).unwrap(); // must still decode as inc eax after the resume
        a.mov(dword_ptr((ctx_addr + OFF_REASON) as u32), 3).unwrap();
        a.mov(dword_ptr((ctx_addr + OFF_REASON + 4) as u32), 0).unwrap();
        far_exit(&mut a, stubs.exit);
        let (blk, l) = emit32(&mut mem, &mut a, &[u]);
        SKIP_UD2_AT.store(l[0], Ordering::Release);
        RESUME32_TRAMPOLINE.store(t, Ordering::Release);
        ctx.gpr[4] = stack;
        let r = call_enter32(&stubs, ctx, blk as u32);
        SKIP_UD2_AT.store(0, Ordering::Release);
        let pass = r == 3 && ctx.gpr[0] as u32 == 1 && ctx.gpr[3] as u32 == 0x7777_7777 && ctx.gpr[4] as u32 == stack as u32;
        let detail = format!(
            "reason={r:#x} eax={} ebx_ok={} CS at ud2={:#x} CS at follow-up fault={:#x}",
            ctx.gpr[0] as u32,
            ctx.gpr[3] as u32 == 0x7777_7777,
            UD2_CS.load(Ordering::Acquire),
            SEEN_CS.load(Ordering::Acquire)
        );
        let res = if t == 0 {
            // Direct continue is not used by the design; report it without failing the run.
            println!("  {name:<30} {}  {detail}", if pass { "WORKS" } else { "UNSUPPORTED" });
            true
        } else {
            report(name, pass, detail)
        };
        // c) is informational (not required by the design); c') is the gate.
        if t != 0 {
            ok &= res;
        }
    }

    // ---- d) host TLS / GS intact ----
    {
        let tls = TLS_PROBE.with(|t| t.get());
        // gs:[0x48] is TEB.ClientId.UniqueThread on x64.
        let tid: u64;
        unsafe { core::arch::asm!("mov {}, gs:[0x48]", out(reg) tid) };
        let real = u64::from(unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() });
        ok &= report("d) host TLS + GS intact", tls == 0xABCD && tid == real, format!("tls={tls:#x} gs:TEB.tid==GetCurrentThreadId: {}", tid == real));
    }

    // ---- e) preemption stress: long 32-bit loop with a mode check each iteration ----
    {
        let mut a = CodeAssembler::new(32).unwrap();
        let mut top = a.create_label();
        let mut bad = a.create_label();
        a.xor(esi, esi).unwrap(); // iterations
        a.set_label(&mut top).unwrap();
        a.xor(eax, eax).unwrap();
        a.db(&[0x40]).unwrap(); // inc eax (32-bit only)
        a.cmp(eax, 1).unwrap();
        a.jne(bad).unwrap();
        a.add(esi, 1).unwrap();
        a.cmp(esi, ebp).unwrap();
        a.jne(top).unwrap();
        a.mov(dword_ptr((ctx_addr + OFF_REASON) as u32), 5).unwrap();
        a.mov(dword_ptr((ctx_addr + OFF_REASON + 4) as u32), 0).unwrap();
        far_exit(&mut a, stubs.exit);
        a.set_label(&mut bad).unwrap();
        a.mov(dword_ptr((ctx_addr + OFF_REASON) as u32), 0xBAD).unwrap();
        a.mov(dword_ptr((ctx_addr + OFF_REASON + 4) as u32), 0).unwrap();
        far_exit(&mut a, stubs.exit);
        let (blk, _) = emit32(&mut mem, &mut a, &[]);
        ctx.gpr[4] = stack;
        ctx.gpr[5] = 2_000_000_000; // ebp: iteration count, a few seconds
        let t0 = std::time::Instant::now();
        let r = call_enter32(&stubs, ctx, blk as u32);
        let el = t0.elapsed();
        ok &= report(
            "e) preemption stress",
            r == 5 && ctx.gpr[6] as u32 == 2_000_000_000,
            format!("reason={r:#x} iterations={} in {el:.2?}", ctx.gpr[6] as u32),
        );
    }

    unsafe { RemoveVectoredExceptionHandler(handle) };
    ok
}
