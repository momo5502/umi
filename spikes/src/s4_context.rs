//! S4/S7: engine context access strategies (ARCHITECTURE §6).
//!
//!  C1 owned FS: enter sets FS base = context block (below 4 GiB). RESULT on Windows 10.0.26300: the
//!     kernel resets a user-written FS base to 0 on context switches, so C1 is unusable there
//!     (see `S4_DIAG=1`). The checks below therefore only run C1 for short, switch-free windows. Checks:
//!     a) fs:[magic] reads correctly in 64-bit and compat mode,
//!     b) the base survives preemption (many threads × long loops, more threads than CPUs),
//!     c) the base survives a VEH continue back into cache code,
//!     d) the host FS base is restored after the exit.
//!  C2 absolute: covered by S1-S3, since all of the spike stubs use it.
//!  C3 TEB TLS slots: TlsAlloc indices < 64 → direct gs:[0x1480 + 8*i] spill in 64-bit mode.
//! Plus a spill/reload microbenchmark per form.

use crate::rt::*;
use core::sync::atomic::{AtomicU64, Ordering};
use iced_x86::code_asm::*;
use windows_sys::Win32::System::Diagnostics::Debug::{AddVectoredExceptionHandler, RemoveVectoredExceptionHandler, EXCEPTION_POINTERS};
use windows_sys::Win32::System::Threading::{TlsAlloc, TlsFree, TlsGetValue};

const OFF_MAGIC: u64 = 0x0F8; // scratch[8]
const BAD: i32 = 0xBAD;

static SKIP_LO: AtomicU64 = AtomicU64::new(u64::MAX);
static SKIP_HI: AtomicU64 = AtomicU64::new(0);
static FS_IN_HANDLER: AtomicU64 = AtomicU64::new(0);

/// Skip ud2s inside [SKIP_LO, SKIP_HI) in place (a continue straight back into 64-bit cache code).
unsafe extern "system" fn veh(info: *mut EXCEPTION_POINTERS) -> i32 {
    let cr = &mut *(*info).ContextRecord;
    if cr.Rip >= SKIP_LO.load(Ordering::Acquire) && cr.Rip < SKIP_HI.load(Ordering::Acquire) {
        let fsb: u64;
        core::arch::asm!("rdfsbase {}", out(reg) fsb);
        FS_IN_HANDLER.store(fsb, Ordering::Release);
        cr.Rip += 2;
        return -1;
    }
    0
}

fn report(name: &str, pass: bool, detail: String) -> bool {
    println!("  {name:<40} {}  {detail}", if pass { "PASS" } else { "FAIL" });
    pass
}

fn far_exit(a: &mut CodeAssembler, exit: u64) {
    let mut b = vec![0xEA];
    b.extend_from_slice(&(exit as u32).to_le_bytes());
    b.extend_from_slice(&0x33u16.to_le_bytes());
    a.db(&b).unwrap();
}

fn set_reason(a: &mut CodeAssembler, ctx: u64, r: i32, bits32: bool) {
    if bits32 {
        a.mov(dword_ptr((ctx + OFF_REASON) as u32), r).unwrap();
        a.mov(dword_ptr((ctx + OFF_REASON + 4) as u32), 0).unwrap();
    } else {
        a.mov(abs(ctx + OFF_REASON), r).unwrap();
    }
}

/// A loop of `ebp` iterations, each checking fs:[magic]. Returns reason 5 on success, BAD on mismatch.
fn fs_loop(mem: &mut LowMem, ctx: u64, exit: u64, bits: u32, magic: u32) -> u64 {
    ctx_loop(mem, ctx, exit, bits, magic, true)
}

/// `via_fs`: C1 (fs:[off]); otherwise C2 (absolute [ctx+off], valid in both modes).
fn ctx_loop(mem: &mut LowMem, ctx: u64, exit: u64, bits: u32, magic: u32, via_fs: bool) -> u64 {
    let mut a = CodeAssembler::new(bits).unwrap();
    let mut top = a.create_label();
    let mut bad = a.create_label();
    a.set_label(&mut top).unwrap();
    let m = if via_fs { dword_ptr(OFF_MAGIC).fs() } else { dword_ptr(ctx + OFF_MAGIC) };
    a.cmp(m, magic as i32).unwrap();
    a.jne(bad).unwrap();
    a.sub(ebp, 1).unwrap();
    a.jnz(top).unwrap();
    set_reason(&mut a, ctx, 5, bits == 32);
    if bits == 32 { far_exit(&mut a, exit) } else { a.jmp(exit).unwrap() }
    a.set_label(&mut bad).unwrap();
    set_reason(&mut a, ctx, BAD, bits == 32);
    if bits == 32 { far_exit(&mut a, exit) } else { a.jmp(exit).unwrap() }
    mem.emit(&mut a)
}

fn host_fsbase() -> u64 {
    let v: u64;
    unsafe { core::arch::asm!("rdfsbase {}", out(reg) v) };
    v
}

/// Diagnostic: write FS base, then poll rdfsbase until it changes or `max` iterations pass.
/// Returns (iterations until change or max, value observed).
pub fn fs_stability() {
    let mut mem = LowMem::new(1 << 16);
    let mut a = CodeAssembler::new(64).unwrap();
    // rcx = value to install, rdx = max iterations. Returns iterations in rax, observed base in [r8].
    let mut top = a.create_label();
    let mut done = a.create_label();
    a.rdfsbase(r9).unwrap();
    a.wrfsbase(rcx).unwrap();
    a.xor(eax, eax).unwrap();
    a.set_label(&mut top).unwrap();
    a.rdfsbase(r10).unwrap();
    a.cmp(r10, rcx).unwrap();
    a.jne(done).unwrap();
    a.add(rax, 1).unwrap();
    a.cmp(rax, rdx).unwrap();
    a.jb(top).unwrap();
    a.set_label(&mut done).unwrap();
    a.mov(qword_ptr(r8), r10).unwrap();
    a.wrfsbase(r9).unwrap();
    a.ret().unwrap();
    let f: extern "win64" fn(u64, u64, *mut u64) -> u64 = unsafe { core::mem::transmute(mem.emit(&mut a) as usize) };
    for value in [0x1000_0000u64, 0x7FF0_0000_0000] {
        for _ in 0..5 {
            let mut seen = 0u64;
            let t0 = std::time::Instant::now();
            let n = f(value, 4_000_000_000, &mut seen);
            println!(
                "  fs base {value:#x}: stable for {n} polls ({:.2?}); changed to {seen:#x}",
                t0.elapsed()
            );
        }
    }
    // Same, but sleeping to force a context switch.
    let mut a = CodeAssembler::new(64).unwrap();
    a.rdfsbase(r9).unwrap();
    a.wrfsbase(rcx).unwrap();
    a.mov(qword_ptr(rdx), r9).unwrap();
    a.ret().unwrap();
    let set: extern "win64" fn(u64, *mut u64) = unsafe { core::mem::transmute(mem.emit(&mut a) as usize) };
    let mut a = CodeAssembler::new(64).unwrap();
    a.rdfsbase(rax).unwrap();
    a.wrfsbase(rcx).unwrap();
    a.ret().unwrap();
    let get_restore: extern "win64" fn(u64) -> u64 = unsafe { core::mem::transmute(mem.emit(&mut a) as usize) };
    let mut orig = 0u64;
    set(0x1000_0000, &mut orig);
    unsafe { windows_sys::Win32::System::Threading::Sleep(50) };
    let seen = get_restore(orig);
    println!("  after Sleep(50): fs base {seen:#x} (expected 0x10000000)");
}

pub fn run() -> bool {
    if std::env::var("S4_DIAG").is_ok() {
        fs_stability();
        return true;
    }
    let caps = umi::host::detect();
    let mut ok = true;
    // rdfsbase faults with #UD when the OS hasn't enabled FSGSBASE.
    let host_fs = if caps.os_fsgsbase { host_fsbase() } else { 0 };
    println!("  host FS base before: {host_fs:#x}");

    // ---- C1 gate: is a user-written FS base preserved across a context switch? ----
    let c1_stable = caps.os_fsgsbase && {
        let mut mem = LowMem::new(1 << 16);
        let mut a = CodeAssembler::new(64).unwrap();
        a.rdfsbase(rax).unwrap();
        a.wrfsbase(rcx).unwrap();
        a.ret().unwrap();
        let swap: extern "win64" fn(u64) -> u64 = unsafe { core::mem::transmute(mem.emit(&mut a) as usize) };
        let mut stable = true;
        for _ in 0..3 {
            let orig = swap(0x1000_0000);
            unsafe { windows_sys::Win32::System::Threading::Sleep(20) };
            stable &= swap(orig) == 0x1000_0000;
        }
        stable
    };
    println!(
        "  C1 owned FS across context switch     {}  (user-written FS base is {} after Sleep; run S4_DIAG=1 for details)",
        if c1_stable { "STABLE" } else { "UNSUPPORTED" },
        if c1_stable { "kept" } else { "reset" }
    );

    // C1 loads through fs: are only safe if the base survives preemption, so they run only when the
    // gate passed (never on Windows 10.0.26300).
    if c1_stable {
        // ---- a) + d): 64-bit and compat fs:[magic] reads, host FS base restored ----
        {
            let mut mem = LowMem::new(1 << 20);
            let ctx = new_context(&mut mem, caps.xcr0);
            let ca = ctx as *mut Context as u64;
            let stubs = build_stubs_full(&mut mem, ca, StubOpts { xsave: true, teb_swap: false, own_fs: true });
            let stack = mem.alloc(0x4000, 64) + 0x3F00;
            ctx.scratch[8] = 0x5EED_1234;
            for bits in [64u32, 32] {
                let blk = fs_loop(&mut mem, ca, stubs.exit, bits, 0x5EED_1234);
                ctx.gpr[4] = stack;
                ctx.gpr[5] = 1000;
                ctx.rip = blk;
                let r = if bits == 32 { call_enter32(&stubs, ctx, blk as u32) } else { call_enter(&stubs) };
                ok &= report(
                    &format!("a) fs:[ctx] in {bits}-bit mode"),
                    r == 5 && host_fsbase() == host_fs,
                    format!("reason={r:#x} host FS restored={}", host_fsbase() == host_fs),
                );
            }

            // ---- c) VEH continue into 64-bit cache code keeps the owned FS base ----
            let mut a = CodeAssembler::new(64).unwrap();
            let mut bad = a.create_label();
            let mut u = a.create_label();
            a.cmp(dword_ptr(OFF_MAGIC).fs(), 0x5EED_1234).unwrap();
            a.jne(bad).unwrap();
            a.set_label(&mut u).unwrap();
            a.ud2().unwrap();
            a.cmp(dword_ptr(OFF_MAGIC).fs(), 0x5EED_1234).unwrap();
            a.jne(bad).unwrap();
            set_reason(&mut a, ca, 6, false);
            a.jmp(stubs.exit).unwrap();
            a.set_label(&mut bad).unwrap();
            set_reason(&mut a, ca, BAD, false);
            a.jmp(stubs.exit).unwrap();
            let (blk, l) = mem.emit_labels(&mut a, &[u]);
            SKIP_LO.store(l[0], Ordering::Release);
            SKIP_HI.store(l[0] + 1, Ordering::Release);
            let h = unsafe { AddVectoredExceptionHandler(1, Some(veh)) };
            ctx.rip = blk;
            ctx.gpr[4] = stack;
            let r = call_enter(&stubs);
            unsafe { RemoveVectoredExceptionHandler(h) };
            let fsh = FS_IN_HANDLER.load(Ordering::Acquire);
            ok &= report(
                "c) owned FS across VEH continue",
                r == 6,
                format!("reason={r:#x} FS base seen in handler={fsh:#x} (ctx={ca:#x})"),
            );
        }
    } else {
        println!("  a)/c) C1 fs:[ctx] checks skipped (C1 unsupported)");
    }

    // ---- b) preemption: 2x CPUs threads, each with its own context and magic ----
    {
        let n: usize = std::env::var("S4_THREADS").ok().and_then(|v| v.parse().ok())
            .unwrap_or(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) * 2);
        let only: u32 = std::env::var("S4_BITS").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let iters: u64 = std::env::var("S4_ITERS").ok().and_then(|v| v.parse().ok()).unwrap_or(300_000_000);
        let t0 = std::time::Instant::now();
        let results: Vec<(u64, u64, bool)> = (0..n)
            .map(|i| {
                std::thread::spawn(move || -> (u64, u64, bool) {
                    let caps = umi::host::detect();
                    let mut mem = LowMem::new(1 << 20);
                    let ctx = new_context(&mut mem, caps.xcr0);
                    let ca = ctx as *mut Context as u64;
                    let stubs = build_stubs_full(&mut mem, ca, StubOpts { xsave: true, teb_swap: false, own_fs: c1_stable });
                    let stack = mem.alloc(0x4000, 64) + 0x3F00;
                    let magic = 0xF500_0000u32 | i as u32;
                    ctx.scratch[8] = u64::from(magic);
                    let before = host_fsbase();
                    let bits = if only != 0 { only } else if i % 2 == 0 { 64 } else { 32 };
                    let blk = ctx_loop(&mut mem, ca, stubs.exit, bits, magic, c1_stable);
                    ctx.gpr[4] = stack;
                    ctx.gpr[5] = iters;
                    ctx.rip = blk;
                    let r = if bits == 32 { call_enter32(&stubs, ctx, blk as u32) } else { call_enter(&stubs) };
                    (r, ctx.gpr[5] & 0xFFFF_FFFF, before == host_fsbase())
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .map(|h| h.join().unwrap())
            .collect();
        let all = results.iter().all(|&(r, left, restored)| r == 5 && left == 0 && restored);
        ok &= report(
            &format!("b) preemption ({}): {n} thr x {iters} it", if c1_stable { "C1" } else { "C2" }),
            all,
            format!("in {:.2?}; failures={}", t0.elapsed(), results.iter().filter(|r| r.0 != 5).count()),
        );
    }

    // ---- C3: inline TEB TLS slots ----
    let (i1, i2) = unsafe { (TlsAlloc(), TlsAlloc()) };
    let inline = i1 < 64 && i2 < 64;
    let mut c3_ok = false;
    if inline {
        let slot = |i: u32| 0x1480 + u64::from(i) * 8;
        // Spill rax into slot1, write a marker via the slot, and check TlsGetValue sees it.
        let mut mem = LowMem::new(1 << 16);
        let mut a = CodeAssembler::new(64).unwrap();
        a.mov(qword_ptr(slot(i1)).gs(), rcx).unwrap();
        a.mov(rax, qword_ptr(slot(i1)).gs()).unwrap();
        a.ret().unwrap();
        let f: extern "win64" fn(u64) -> u64 = unsafe { core::mem::transmute(mem.emit(&mut a) as usize) };
        let v = f(0x7357_7357);
        c3_ok = v == 0x7357_7357 && unsafe { TlsGetValue(i1) } as u64 == 0x7357_7357;
    }
    ok &= report("C3: inline TLS slots spill", inline && c3_ok, format!("TlsAlloc indices {i1}, {i2}"));
    unsafe {
        TlsFree(i1);
        TlsFree(i2);
    }

    // ---- microbenchmark: spill + reload per form ----
    {
        let mut mem = LowMem::new(1 << 16);
        let cell = mem.alloc(64, 64);
        let i = unsafe { TlsAlloc() };
        let c3_inline = i < 64;
        let forms: [(&str, AsmMemoryOperand); 3] = [
            ("C1 fs:[off]", qword_ptr(0x40u64).fs()),
            ("C2 [abs32]", qword_ptr(cell)),
            ("C3 gs:[TlsSlots+i]", qword_ptr(0x1480 + u64::from(i) * 8).gs()),
        ];
        for (name, m) in forms {
            if name.starts_with("C1") && !c1_stable {
                println!("  bench {name:<22} skipped (C1 unsupported on this host)");
                continue;
            }
            if name.starts_with("C3") && !c3_inline {
                println!("  bench {name:<22} skipped (TlsAlloc index {i} is not an inline slot)");
                continue;
            }
            let mut a = CodeAssembler::new(64).unwrap();
            if name.starts_with("C1") {
                a.rdfsbase(r8).unwrap();
                a.mov(rax, cell - 0x40).unwrap();
                a.wrfsbase(rax).unwrap();
            }
            let mut top = a.create_label();
            a.set_label(&mut top).unwrap();
            for _ in 0..8 {
                a.mov(m, rdx).unwrap();
                a.mov(rdx, m).unwrap();
            }
            a.sub(rcx, 1).unwrap();
            a.jnz(top).unwrap();
            if name.starts_with("C1") {
                a.wrfsbase(r8).unwrap();
            }
            a.ret().unwrap();
            let f: extern "win64" fn(u64) = unsafe { core::mem::transmute(mem.emit(&mut a) as usize) };
            const N: u64 = 10_000_000;
            f(1000);
            let t0 = rdtsc();
            f(N);
            let c = (rdtsc() - t0) as f64 / (N * 8) as f64;
            println!("  bench {name:<22} {c:.2} TSC cycles per dependent spill+reload pair");
        }
        unsafe { TlsFree(i) };
    }
    if caps.os_fsgsbase {
        ok &= report("d) host FS base unchanged at end", host_fsbase() == host_fs, format!("{:#x}", host_fsbase()));
    }
    ok
}
