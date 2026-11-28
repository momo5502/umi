//! S1: dispatcher enter/exit round trip.
//!
//! The guest block increments RAX and XMM0, then exits. That proves GPR and vector state survive the
//! host round trip, and that host callee-saved state is preserved (Rust would misbehave otherwise).

use crate::rt::*;
use iced_x86::code_asm::*;

fn bench(use_xsave: bool) -> Option<f64> {
    let caps = umi::host::detect();
    let mut mem = LowMem::new(1 << 20);
    let ctx = new_context(&mut mem, caps.xcr0);
    let ctx_addr = ctx as *mut Context as u64;
    let stubs = build_stubs(&mut mem, ctx_addr, use_xsave);

    let mut a = CodeAssembler::new(64).unwrap();
    a.add(rax, 1).unwrap();
    a.pcmpeqd(xmm1, xmm1).unwrap();
    a.psubq(xmm0, xmm1).unwrap();
    a.mov(abs(ctx_addr + OFF_REASON), 7).unwrap();
    a.jmp(stubs.exit).unwrap();
    let block = mem.emit(&mut a);

    ctx.rip = block;
    ctx.gpr[4] = 0x1234_5670; // guest RSP: never dereferenced by this block
    const N: u64 = 1_000_000;
    // Warm up.
    for _ in 0..1000 {
        assert_eq!(call_enter(&stubs), 7);
        ctx.rip = block;
    }
    let t0 = rdtsc();
    for _ in 0..N {
        call_enter(&stubs);
        ctx.rip = block;
    }
    let cycles = (rdtsc() - t0) as f64 / N as f64;

    let total = N + 1000;
    let rax_ok = ctx.gpr[0] == total;
    let rsp_ok = ctx.gpr[4] == 0x1234_5670;
    let xmm0v = u64::from_le_bytes(ctx.xsave[160..168].try_into().unwrap());
    let xmm_ok = !use_xsave || xmm0v == total;
    println!(
        "  xsave={use_xsave:<5}  {cycles:7.1} TSC cycles/round trip   rax_ok={rax_ok} rsp_ok={rsp_ok} xmm0_ok={xmm_ok} (xmm0={xmm0v})"
    );
    (rax_ok && rsp_ok && xmm_ok).then_some(cycles)
}

pub fn run() -> bool {
    println!("S1 dispatcher round trip (C2 absolute context):");
    let a = bench(false);
    let b = bench(true);
    a.is_some() && b.is_some()
}
