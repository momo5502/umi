//! S2: synchronous faults in cache code, delivered through a first-in-line VEH and converted into
//! an exit with exact guest state. Covers an access violation, int3, ud2 and #DE, plus resuming the
//! guest after the fault.

use crate::rt::*;
use core::sync::atomic::{AtomicU64, Ordering};
use iced_x86::code_asm::*;
use windows_sys::Win32::Foundation::{EXCEPTION_BREAKPOINT, EXCEPTION_ILLEGAL_INSTRUCTION, EXCEPTION_INT_DIVIDE_BY_ZERO, STATUS_ACCESS_VIOLATION};
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, RemoveVectoredExceptionHandler, EXCEPTION_POINTERS};

const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
const EXCEPTION_CONTINUE_SEARCH: i32 = 0;

pub const REASON_FAULT: u64 = 0x100;

// Published before the handler is installed. A real engine maps cache ranges to vCPU contexts.
static CACHE_LO: AtomicU64 = AtomicU64::new(0);
static CACHE_HI: AtomicU64 = AtomicU64::new(0);
static CTX: AtomicU64 = AtomicU64::new(0);
static EXIT_FROM_HANDLER: AtomicU64 = AtomicU64::new(0);

/// Capture-and-redirect only: no allocation, no embedder code.
unsafe extern "system" fn veh(info: *mut EXCEPTION_POINTERS) -> i32 {
    let rec = &*(*info).ExceptionRecord;
    let cr = &mut *(*info).ContextRecord;
    let pc = cr.Rip;
    if pc < CACHE_LO.load(Ordering::Acquire) || pc >= CACHE_HI.load(Ordering::Acquire) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    let ctx = &mut *(CTX.load(Ordering::Acquire) as *mut Context);
    ctx.gpr = [
        cr.Rax, cr.Rcx, cr.Rdx, cr.Rbx, cr.Rsp, cr.Rbp, cr.Rsi, cr.Rdi, cr.R8, cr.R9, cr.R10, cr.R11, cr.R12, cr.R13, cr.R14,
        cr.R15,
    ];
    ctx.rflags = u64::from(cr.EFlags);
    // A real engine maps host pc → guest pc via recovery metadata. Here guest code runs in place,
    // so the two are the same.
    ctx.fault_pc = pc;
    ctx.rip = pc;
    ctx.fault_addr = if rec.NumberParameters >= 2 { rec.ExceptionInformation[1] as u64 } else { 0 };
    ctx.reason = REASON_FAULT | (rec.ExceptionCode as u32 as u64) << 16;
    // Vector state stays live: NtContinue restores it from the record (the guest's values), and the
    // exit tail XSAVEs it.
    cr.Rsp = ctx.host_rsp;
    cr.Rip = EXIT_FROM_HANDLER.load(Ordering::Acquire);
    EXCEPTION_CONTINUE_EXECUTION
}

struct Case {
    name: &'static str,
    code: i32,
    build: fn(&mut CodeAssembler),
    fault_addr: Option<u64>,
}

fn pattern(i: usize) -> u64 {
    0x1111_0000_0000_0000u64.wrapping_mul(i as u64 + 1) ^ 0xA5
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
    assert!(!handle.is_null());

    let cases = [
        Case { name: "access violation", code: STATUS_ACCESS_VIOLATION, build: |a| a.mov(rbx, qword_ptr(r13 + 0x10)).unwrap(), fault_addr: Some(0x10) },
        Case { name: "int3", code: EXCEPTION_BREAKPOINT, build: |a| a.int3().unwrap(), fault_addr: None },
        Case { name: "ud2", code: EXCEPTION_ILLEGAL_INSTRUCTION, build: |a| a.ud2().unwrap(), fault_addr: None },
        Case { name: "#DE", code: EXCEPTION_INT_DIVIDE_BY_ZERO, build: |a| a.div(r13).unwrap(), fault_addr: None },
    ];

    let mut ok = true;
    for case in &cases {
        // Block: [faulting insn] ; add r14, 1 ; exit(9)
        let mut a = CodeAssembler::new(64).unwrap();
        let mut fl = a.create_label();
        a.set_label(&mut fl).unwrap();
        (case.build)(&mut a);
        let mut after = a.create_label();
        a.set_label(&mut after).unwrap();
        a.add(r14, 1).unwrap();
        a.mov(abs(ctx_addr + OFF_REASON), 9).unwrap();
        a.jmp(stubs.exit).unwrap();
        let (_, l) = mem.emit_labels(&mut a, &[fl, after]);
        let (fault_ip, after_ip) = (l[0], l[1]);

        for (i, g) in ctx.gpr.iter_mut().enumerate() {
            *g = pattern(i);
        }
        ctx.gpr[4] = stack;
        ctx.gpr[13] = 0; // r13: null base for the AV, zero divisor for #DE
        ctx.gpr[0] = 7; // rax/rdx: dividend for #DE
        ctx.gpr[2] = 0;
        ctx.rflags = 0x202 | 0x1; // CF set: must survive
        ctx.rip = fault_ip;
        let expected = ctx.gpr;
        // Guest XMM3 pattern in the legacy area (offset 160 + 3*16); mark SSE in XSTATE_BV.
        ctx.xsave[208..216].copy_from_slice(&0xDEAD_BEEF_CAFE_F00Du64.to_le_bytes());
        ctx.xsave[512] |= 0b10;

        let t0 = rdtsc();
        let reason = call_enter(&stubs);
        let t1 = rdtsc();
        let code_ok = reason == REASON_FAULT | (case.code as u32 as u64) << 16;
        let pc_ok = ctx.fault_pc == fault_ip;
        let addr_ok = case.fault_addr.is_none_or(|fa| ctx.fault_addr == fa);
        let regs_ok = ctx.gpr == expected;
        let flags_ok = ctx.rflags & 1 == 1;
        let xmm_ok = u64::from_le_bytes(ctx.xsave[208..216].try_into().unwrap()) == 0xDEAD_BEEF_CAFE_F00D;

        // Resume after the faulting instruction (int3-style trap semantics for every case here).
        ctx.rip = after_ip;
        let r2 = call_enter(&stubs);
        let resume_ok = r2 == 9 && ctx.gpr[14] == expected[14] + 1;

        let pass = code_ok && pc_ok && addr_ok && regs_ok && flags_ok && xmm_ok && resume_ok;
        ok &= pass;
        println!(
            "  {:<17} {}  code={code_ok} pc={pc_ok} addr={addr_ok} gprs={regs_ok} flags={flags_ok} xmm={xmm_ok} resume={resume_ok}  ({} cycles fault→exit)",
            case.name,
            if pass { "PASS" } else { "FAIL" },
            t1 - t0
        );
        if !regs_ok {
            for ((name, got), want) in GPR_NAMES.iter().zip(ctx.gpr).zip(expected) {
                if got != want {
                    println!("      {name} = {got:#x}, expected {want:#x}");
                }
            }
        }
    }

    // Steady-state latency: repeated AV faults.
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(rbx, qword_ptr(r13 + 0x10)).unwrap();
    let blk = mem.emit(&mut a);
    ctx.gpr[13] = 0;
    ctx.gpr[4] = stack;
    const N: u64 = 20_000;
    let t0 = rdtsc();
    for _ in 0..N {
        ctx.rip = blk;
        call_enter(&stubs);
    }
    println!("  steady-state AV fault→exit round trip: {:.0} TSC cycles", (rdtsc() - t0) as f64 / N as f64);

    unsafe { RemoveVectoredExceptionHandler(handle) };
    ok
}
