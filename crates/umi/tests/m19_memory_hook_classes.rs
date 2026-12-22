//! Memory hooks for every class of data access: REP strings (and their partial completion),
//! ENTER/LEAVE, dispatcher-emulated stack/far/segment accesses, x87/SSE/XSAVE state, masked moves,
//! gathers and scatters. Addresses 0x1300_0000..0x1380_0000.

use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::Arc;
use umi::{reg, Engine, Exit, Fault, MemAccess, Mode, Prot, Seg, Vcpu};

const R: MemAccess = MemAccess::Read;
const W: MemAccess = MemAccess::Write;

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    at: Vec<u64>,
    data: u64,
    stack: u64,
}

/// Code (RX), data (RW, 64 KiB) and stack (RW, its own mapping) at `base`.
fn guest(base: u64, mode: Mode, emit: impl FnOnce(&mut CodeAssembler, u64) -> Vec<CodeLabel>) -> Guest {
    let engine = Engine::new().unwrap();
    let (data, stack) = (base + 0x1_0000, base + 0x3_0000);
    engine.map(base, 0x1_0000, Prot::RX).unwrap();
    engine.map(data, 0x1_0000, Prot::RW).unwrap();
    engine.map(stack, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(mode.bitness()).unwrap();
    let labels = emit(&mut a, data);
    let result = a.assemble_options(base, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(base, &result.inner.code_buffer).unwrap();
    let at = labels.iter().map(|l| result.label_ip(l).unwrap()).collect();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.set_mode(mode);
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = stack + 0x8000;
    Guest { engine, cpu, at, data, stack: stack + 0x8000 }
}

fn label(a: &mut CodeAssembler) -> CodeLabel {
    let mut l = a.create_label();
    a.set_label(&mut l).unwrap();
    l
}

type Ev = (MemAccess, u64, usize, Vec<u8>);

fn events(cpu: &Vcpu) -> Vec<Ev> {
    cpu.memory_events().map(|e| (e.kind, e.addr, e.size, e.data.to_vec())).collect()
}

fn shape(cpu: &Vcpu) -> Vec<(MemAccess, u64, usize)> {
    cpu.memory_events().map(|e| (e.kind, e.addr, e.size)).collect()
}

fn watch_all(cpu: &mut Vcpu, ranges: &[(u64, u64)]) {
    cpu.set_memory_watch(R, ranges);
    cpu.set_memory_watch(W, ranges);
}

#[test]
fn rep_strings_report_every_element_in_order_and_charge_once() {
    let mut g = guest(0x1300_0000, Mode::X64, |a, _| {
        let movs = label(a);
        a.rep().movsb().unwrap();
        let stos = label(a);
        a.std().unwrap();
        a.rep().stosq().unwrap();
        a.cld().unwrap();
        let cmps = label(a);
        a.repe().cmpsb().unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![movs, stos, cmps, end]
    });
    let [movs, stos, cmps, end] = g.at[..] else { unreachable!() };
    let (src, dst) = (g.data, g.data + 0x100);
    g.engine.write(src, b"abcd").unwrap();
    let st = g.cpu.state_mut();
    (st.gpr[reg::RSI], st.gpr[reg::RDI], st.gpr[reg::RCX]) = (src, dst, 4);
    watch_all(&mut g.cpu, &[(src + 1, src + 3), (dst + 2, dst + 4)]);
    g.cpu.set_budget(Some(1000));
    assert_eq!(g.cpu.run(), Exit::Memory { pc: movs, next: stos });
    assert_eq!(
        events(&g.cpu),
        vec![(R, src + 1, 1, b"b".to_vec()), (R, src + 2, 1, b"c".to_vec()), (W, dst + 2, 1, b"c".to_vec()), (W, dst + 3, 1, b"d".to_vec())]
    );
    assert_eq!(g.cpu.state().gpr[reg::RCX], 0);
    assert_eq!(g.cpu.budget_left(), Some(999), "a REP instruction is charged once");
    // Descending stores (DF=1): the elements from the highest down.
    let st = g.cpu.state_mut();
    (st.gpr[reg::RDI], st.gpr[reg::RCX], st.gpr[reg::RAX]) = (dst + 0x18, 3, 0x1122);
    watch_all(&mut g.cpu, &[(dst, dst + 0x20)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: stos + 1, next: cmps - 1 });
    assert_eq!(shape(&g.cpu), vec![(W, dst + 0x18, 8), (W, dst + 0x10, 8), (W, dst + 8, 8)]);
    // REPE CMPS stops at the first difference.
    g.engine.write(dst, b"abXd").unwrap();
    let st = g.cpu.state_mut();
    (st.gpr[reg::RSI], st.gpr[reg::RDI], st.gpr[reg::RCX]) = (src, dst, 4);
    watch_all(&mut g.cpu, &[(src, src + 4)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: cmps, next: end });
    assert_eq!(shape(&g.cpu), vec![(R, src, 1), (R, src + 1, 1), (R, src + 2, 1)]);
    assert_eq!(g.cpu.state().gpr[reg::RCX], 1);
    // A zero count accesses nothing.
    g.cpu.state_mut().rip = movs;
    g.cpu.state_mut().gpr[reg::RCX] = 0;
    watch_all(&mut g.cpu, &[(0, u64::MAX)]);
    assert!(matches!(g.cpu.run(), Exit::Syscall { pc, .. } if pc == end));
}

#[test]
fn a_rep_fault_reports_the_completed_elements_first() {
    let mut g = guest(0x1304_0000, Mode::X64, |a, _| {
        let movs = label(a);
        a.rep().movsb().unwrap();
        a.syscall().unwrap();
        vec![movs]
    });
    let [movs] = g.at[..] else { unreachable!() };
    // The destination's last 2 bytes are on an inaccessible page.
    let page = g.data + 0x2000;
    g.engine.protect_range(page, 0x1000, Prot::NONE).unwrap();
    let (src, dst) = (g.data, page - 2);
    g.engine.write(src, b"wxyz").unwrap();
    let st = g.cpu.state_mut();
    (st.gpr[reg::RSI], st.gpr[reg::RDI], st.gpr[reg::RCX]) = (src, dst, 4);
    g.cpu.set_memory_watch(W, &[(dst, dst + 4)]);
    g.cpu.set_budget(Some(100));
    assert_eq!(g.cpu.run(), Exit::Memory { pc: movs, next: movs });
    assert_eq!(events(&g.cpu), vec![(W, dst, 1, b"w".to_vec()), (W, dst + 1, 1, b"x".to_vec())]);
    assert_eq!(g.cpu.state().gpr[reg::RCX], 2);
    let e = g.cpu.run();
    assert!(matches!(e, Exit::Fault { pc, fault: Fault::Access { .. } } if pc == movs), "{e:?}");
    assert_eq!(events(&g.cpu), vec![], "the failing element reports nothing");
    assert_eq!(g.cpu.budget_left(), Some(100), "nothing retired");
}

#[test]
fn a_long_rep_is_reported_in_parts() {
    let mut g = guest(0x1308_0000, Mode::X64, |a, _| {
        let stos = label(a);
        a.rep().stosb().unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![stos, end]
    });
    let [stos, end] = g.at[..] else { unreachable!() };
    let st = g.cpu.state_mut();
    (st.gpr[reg::RDI], st.gpr[reg::RCX]) = (g.data, 5000);
    g.cpu.set_memory_watch(W, &[(g.data, g.data + 5000)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: stos, next: stos });
    assert_eq!(g.cpu.memory_events().count(), 4096);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: stos, next: end });
    assert_eq!(g.cpu.memory_events().count(), 904);
    assert_eq!(g.cpu.memory_events().last().unwrap().addr, g.data + 4999);
}

#[test]
fn rep_under_single_step_traps_every_iteration() {
    let mut g = guest(0x130C_0000, Mode::X86, |a, _| {
        let stos = label(a);
        a.rep().stosd().unwrap();
        let end = label(a);
        a.int3().unwrap();
        vec![stos, end]
    });
    let [stos, end] = g.at[..] else { unreachable!() };
    let st = g.cpu.state_mut();
    (st.gpr[reg::RDI], st.gpr[reg::RCX]) = (g.data, 2);
    st.rflags |= 0x100;
    g.cpu.set_memory_watch(W, &[(g.data, g.data + 8)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: stos, next: stos });
    assert_eq!(shape(&g.cpu), vec![(W, g.data, 4)]);
    assert_eq!(g.cpu.run(), Exit::SingleStep { pc: stos, next: stos });
    assert_eq!(g.cpu.run(), Exit::Memory { pc: stos, next: end });
    assert_eq!(shape(&g.cpu), vec![(W, g.data + 4, 4)]);
    assert_eq!(g.cpu.run(), Exit::SingleStep { pc: stos, next: end });
}

#[test]
fn enter_reports_its_accesses_in_order_and_leave_reads_the_frame() {
    let mut g = guest(0x1310_0000, Mode::X64, |a, _| {
        let enter = label(a);
        a.enter(0x10, 2).unwrap();
        let leave = label(a);
        a.leave().unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![enter, leave, end]
    });
    let [enter, leave, end] = g.at[..] else { unreachable!() };
    // rbp == rsp: the frame-pointer copy reads what the first push just wrote.
    let top = g.stack;
    g.cpu.state_mut().gpr[reg::RBP] = top;
    watch_all(&mut g.cpu, &[(top - 0x40, top + 0x40)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: enter, next: leave });
    let q = |v: u64| v.to_le_bytes().to_vec();
    assert_eq!(events(&g.cpu), vec![(W, top - 8, 8, q(top)), (R, top - 8, 8, q(top)), (W, top - 16, 8, q(top)), (W, top - 24, 8, q(top - 8))]);
    assert_eq!(g.cpu.state().gpr[reg::RBP], top - 8);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: leave, next: end });
    assert_eq!(events(&g.cpu), vec![(R, top - 8, 8, q(top))]);
}

#[test]
fn dispatcher_emulated_stack_far_and_segment_accesses() {
    // x86: popfd, mov ds, [m], push ds, call far [m] (to x64), retf back.
    let mut g = guest(0x1314_0000, Mode::X86, |a, data| {
        let popf = label(a);
        a.popfd().unwrap();
        let movds = label(a);
        a.mov(ds, word_ptr(data as u32 + 0x10)).unwrap();
        let pushds = label(a);
        a.push(ds).unwrap();
        let call = label(a);
        a.call(fword_ptr(data as u32)).unwrap();
        let back = label(a);
        a.sysenter().unwrap();
        vec![popf, movds, pushds, call, back]
    });
    let [popf, movds, pushds, call, back] = g.at[..] else { unreachable!() };
    let far = 0x1314_8000u64;
    let mut a = CodeAssembler::new(64).unwrap();
    a.db(&[0xCB]).unwrap(); // retf (32-bit pops)
    g.engine.write(far, &a.assemble(far).unwrap()).unwrap();
    let mut ptr = (far as u32).to_le_bytes().to_vec();
    ptr.extend_from_slice(&0x33u16.to_le_bytes());
    g.engine.write(g.data, &ptr).unwrap();
    g.engine.write(g.data + 0x10, &0x2Bu16.to_le_bytes()).unwrap();
    let top = g.stack;
    g.engine.write(top, &0x202u32.to_le_bytes()).unwrap();
    watch_all(&mut g.cpu, &[(top - 0x20, top + 0x20), (g.data, g.data + 0x20)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: popf, next: movds });
    assert_eq!(events(&g.cpu), vec![(R, top, 4, 0x202u32.to_le_bytes().to_vec())]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: movds, next: pushds });
    assert_eq!(events(&g.cpu), vec![(R, g.data + 0x10, 2, 0x2Bu16.to_le_bytes().to_vec())]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: pushds, next: call });
    assert_eq!(shape(&g.cpu), vec![(W, top, 4)]);
    // The far call reads the pointer, then pushes CS and the return address.
    assert_eq!(g.cpu.run(), Exit::Memory { pc: call, next: far });
    assert_eq!(g.cpu.mode(), Mode::X64, "registers and mode are as after the instruction");
    assert_eq!(shape(&g.cpu), vec![(R, g.data, 6), (W, top - 4, 4), (W, top - 8, 4)]);
    assert_eq!(events(&g.cpu)[2].3, (back as u32).to_le_bytes().to_vec());
    // The retf (64-bit code, 32-bit pops) reads them back.
    assert_eq!(g.cpu.run(), Exit::Memory { pc: far, next: back });
    assert_eq!(shape(&g.cpu), vec![(R, top - 8, 4), (R, top - 4, 4)]);
    assert_eq!(g.cpu.mode(), Mode::X86);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
}

#[test]
fn x87_sse_and_xsave_state() {
    let mut g = guest(0x1318_0000, Mode::X64, |a, data| {
        let fx = label(a);
        a.fxsave64(ptr(data)).unwrap();
        let fxr = label(a);
        a.fxrstor64(ptr(data)).unwrap();
        let env = label(a);
        a.fnstenv(ptr(data + 0x400)).unwrap();
        let ldenv = label(a);
        a.fldenv(ptr(data + 0x400)).unwrap();
        let save = label(a);
        a.fnsave(ptr(data + 0x800)).unwrap();
        let rstor = label(a);
        a.frstor(ptr(data + 0x800)).unwrap();
        let xs = label(a);
        a.xsave64(ptr(data + 0x1000)).unwrap();
        let xr = label(a);
        a.xrstor64(ptr(data + 0x1000)).unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![fx, fxr, env, ldenv, save, rstor, xs, xr, end]
    });
    let [fx, fxr, env, ldenv, save, rstor, xs, xr, end] = g.at[..] else { unreachable!() };
    let d = g.data;
    watch_all(&mut g.cpu, &[(d, d + 0x3000)]);
    let expect = [(fx, fxr, W, d, 512), (fxr, env, R, d, 512), (env, ldenv, W, d + 0x400, 28), (ldenv, save, R, d + 0x400, 28), (save, rstor, W, d + 0x800, 108), (rstor, xs, R, d + 0x800, 108)];
    for (pc, next, kind, addr, size) in expect {
        assert_eq!(g.cpu.run(), Exit::Memory { pc, next });
        assert_eq!(shape(&g.cpu), vec![(kind, addr, size)], "{pc:#x}");
    }
    // XSAVE with every component requested: legacy region, header, then the extended components.
    let st = g.cpu.state_mut();
    (st.gpr[reg::RAX], st.gpr[reg::RDX]) = (u64::from(u32::MAX), u64::from(u32::MAX));
    assert_eq!(g.cpu.run(), Exit::Memory { pc: xs, next: xr });
    let ev = events(&g.cpu);
    assert_eq!((ev[0].0, ev[0].1, ev[0].2), (W, d + 0x1000, 512));
    assert_eq!((ev[1].0, ev[1].1, ev[1].2), (W, d + 0x1200, 64));
    assert!(ev.len() > 2, "AVX state at least");
    assert!(ev.windows(2).all(|w| w[0].1 < w[1].1));
    // The stored FIP is the guest's (the dispatcher fixes it after the native save): the event
    // has the final bytes.
    for (_, addr, size, data) in &ev {
        let mut now = vec![0u8; *size];
        g.engine.read(*addr, &mut now).unwrap();
        assert_eq!(&now, data);
    }
    assert_eq!(g.cpu.run(), Exit::Memory { pc: xr, next: end });
    let back: Vec<_> = shape(&g.cpu).into_iter().map(|(_, a, n)| (a, n)).collect();
    assert_eq!(back, ev.iter().map(|e| (e.1, e.2)).collect::<Vec<_>>());
    assert!(g.cpu.memory_events().all(|e| e.kind == R));
}

#[test]
fn masked_moves_report_the_enabled_elements() {
    let mut g = guest(0x131C_0000, Mode::X64, |a, data| {
        let mm = label(a);
        a.maskmovdqu(xmm0, xmm1).unwrap();
        let vm = label(a);
        a.vmaskmovps(xmmword_ptr(data + 0x100), xmm2, xmm3).unwrap();
        let ld = label(a);
        a.vmaskmovps(xmm4, xmm2, xmmword_ptr(data + 0x200)).unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![mm, vm, ld, end]
    });
    let [mm, vm, ld, end] = g.at[..] else { unreachable!() };
    let d = g.data;
    // Byte mask: bytes 0..4 and 8.
    let mut m = [0u8; 16];
    m[..4].fill(0x80);
    m[8] = 0xFF;
    g.cpu.set_xmm(0, 0x0F0E_0D0C_0B0A_0908_0706_0504_0302_0100);
    g.cpu.set_xmm(1, u128::from_le_bytes(m));
    // Element mask: elements 0 and 2.
    g.cpu.set_xmm(2, 0x8000_0000_0000_0000_8000_0000);
    g.cpu.set_xmm(3, 0x4444_4444_3333_3333_2222_2222_1111_1111);
    g.cpu.state_mut().gpr[reg::RDI] = d;
    watch_all(&mut g.cpu, &[(d, d + 0x300)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: mm, next: vm });
    assert_eq!(events(&g.cpu), vec![(W, d, 4, vec![0, 1, 2, 3]), (W, d + 8, 1, vec![8])]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: vm, next: ld });
    assert_eq!(events(&g.cpu), vec![(W, d + 0x100, 4, vec![0x11; 4]), (W, d + 0x108, 4, vec![0x33; 4])]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: ld, next: end });
    assert_eq!(shape(&g.cpu), vec![(R, d + 0x200, 4), (R, d + 0x208, 4)]);
}

#[test]
fn gathers_report_lanes_in_order_and_complete_lanes_before_a_fault() {
    if !std::arch::is_x86_feature_detected!("avx2") {
        return;
    }
    let mut g = guest(0x1320_0000, Mode::X64, |a, _| {
        let gather = label(a);
        a.vpgatherdd_3(xmm0, ptr(rbx + xmm1 * 4), xmm2).unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![gather, end]
    });
    let [gather, end] = g.at[..] else { unreachable!() };
    let d = g.data;
    for i in 0..8u32 {
        g.engine.write(d + 4 * u64::from(i), &(100 + i).to_le_bytes()).unwrap();
    }
    g.cpu.state_mut().gpr[reg::RBX] = d;
    let lanes = |idx: [u32; 4]| idx.iter().rev().fold(0u128, |v, &i| v << 32 | u128::from(i));
    g.cpu.set_xmm(1, lanes([3, 1, 7, 0]));
    g.cpu.set_xmm(2, lanes([0x8000_0000, 0x8000_0000, 0, 0x8000_0000]));
    g.cpu.set_memory_watch(R, &[(d, d + 0x20)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: gather, next: end });
    let v = |n: u32| n.to_le_bytes().to_vec();
    assert_eq!(events(&g.cpu), vec![(R, d + 12, 4, v(103)), (R, d + 4, 4, v(101)), (R, d, 4, v(100))]);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    // Lane 2 faults: lanes 0 and 1 complete first (lane 3 is off: it may complete either way).
    g.engine.protect_range(d + 0x2000, 0x1000, Prot::NONE).unwrap();
    g.cpu.state_mut().rip = gather;
    g.cpu.set_xmm(1, lanes([3, 1, 0x2000 / 4, 0]));
    g.cpu.set_xmm(2, lanes([0x8000_0000, 0x8000_0000, 0x8000_0000, 0]));
    g.cpu.set_memory_watch(R, &[(d, d + 0x3000)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: gather, next: gather });
    assert_eq!(events(&g.cpu), vec![(R, d + 12, 4, v(103)), (R, d + 4, 4, v(101))]);
    let e = g.cpu.run();
    assert!(matches!(e, Exit::Fault { pc, .. } if pc == gather), "{e:?}");
    assert_eq!(events(&g.cpu), vec![]);
}

#[test]
fn avx512_masked_moves_gathers_and_scatters() {
    if !std::arch::is_x86_feature_detected!("avx512f") {
        return;
    }
    let mut g = guest(0x1324_0000, Mode::X64, |a, data| {
        let st = label(a);
        a.vmovdqu32(zmmword_ptr(data).k1(), zmm0).unwrap();
        let cmp = label(a);
        a.vpcompressd(zmmword_ptr(data + 0x100).k1(), zmm0).unwrap();
        let sc = label(a);
        a.vpscatterdd(ptr(rbx + zmm1 * 4).k2(), zmm0).unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![st, cmp, sc, end]
    });
    let [st, cmp, sc, end] = g.at[..] else { unreachable!() };
    let d = g.data;
    // zmm0 = 0..16, k1 = lanes 1, 2, 5; zmm1 indices = 15 - i, k2 = lanes 0 and 3.
    let mut z0 = Vec::new();
    (0..16u32).for_each(|i| z0.extend_from_slice(&i.to_le_bytes()));
    let mut z1 = Vec::new();
    (0..16u32).for_each(|i| z1.extend_from_slice(&(0x80 + 15 - i).to_le_bytes()));
    set_zmm(&mut g.cpu, 0, &z0);
    set_zmm(&mut g.cpu, 1, &z1);
    set_k(&mut g.cpu, 1, 0b10_0110);
    set_k(&mut g.cpu, 2, 0b1001);
    g.cpu.state_mut().gpr[reg::RBX] = d;
    watch_all(&mut g.cpu, &[(d, d + 0x400)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: st, next: cmp });
    assert_eq!(shape(&g.cpu), vec![(W, d + 4, 8), (W, d + 20, 4)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: cmp, next: sc });
    assert_eq!(shape(&g.cpu), vec![(W, d + 0x100, 12)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: sc, next: end });
    let v = |n: u32| n.to_le_bytes().to_vec();
    assert_eq!(events(&g.cpu), vec![(W, d + 4 * 0x8F, 4, v(0)), (W, d + 4 * 0x8C, 4, v(3))]);
}

fn set_zmm(cpu: &mut Vcpu, i: usize, v: &[u8]) {
    // Through a guest instruction would need code; the xsave area layout is the host's.
    let comp = |c: u32| core::arch::x86_64::__cpuid_count(0xD, c);
    let area = cpu.xsave_area();
    area[160 + 16 * i..176 + 16 * i].copy_from_slice(&v[..16]);
    let y = comp(2).ebx as usize + 16 * i;
    area[y..y + 16].copy_from_slice(&v[16..32]);
    let z = comp(6).ebx as usize + 32 * i;
    area[z..z + 32].copy_from_slice(&v[32..64]);
    area[512] |= 0b110_0110;
}

fn set_k(cpu: &mut Vcpu, i: usize, v: u64) {
    let off = core::arch::x86_64::__cpuid_count(0xD, 5).ebx as usize + 8 * i;
    let area = cpu.xsave_area();
    area[off..off + 8].copy_from_slice(&v.to_le_bytes());
    area[512] |= 0b10_0000;
}

#[test]
fn excluded_instructions_are_refused_explicitly() {
    // AMX tile loads (rows and stride from the tile configuration) are a documented exclusion:
    // `Unsupported` before anything runs, whatever the host supports.
    let mut g = guest(0x1328_0000, Mode::X64, |a, _| {
        let tile = label(a);
        a.tileloadd(tmm0, ptr(rax + rcx)).unwrap();
        a.syscall().unwrap();
        vec![tile]
    });
    let [tile] = g.at[..] else { unreachable!() };
    g.cpu.state_mut().gpr[reg::RAX] = g.data;
    g.cpu.set_memory_watch(R, &[(g.data, g.data + 1)]);
    assert!(matches!(g.cpu.run(), Exit::Unsupported { pc, .. } if pc == tile));
    assert_eq!(g.cpu.state().rip, tile);
}

#[test]
fn branches_stack_operands_xlat_and_cmpxchg16b() {
    let mut g = guest(0x132C_0000, Mode::X64, |a, data| {
        let mut f = a.create_label();
        let call = label(a);
        a.call(qword_ptr(data)).unwrap();
        let pop = label(a);
        a.pop(qword_ptr(rsp + 8)).unwrap();
        let xlat = label(a);
        a.xlatb().unwrap();
        let cmpx = label(a);
        a.lock().cmpxchg16b(xmmword_ptr(data + 0x40)).unwrap();
        let jmp = label(a);
        a.jmp(qword_ptr(data + 8)).unwrap();
        a.int3().unwrap();
        a.set_label(&mut f).unwrap();
        a.ret().unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![call, pop, xlat, cmpx, jmp, f, end]
    });
    let [call, pop, xlat, cmpx, jmp, f, end] = g.at[..] else { unreachable!() };
    let ret = f;
    let d = g.data;
    g.engine.write(d, &f.to_le_bytes()).unwrap();
    g.engine.write(d + 8, &end.to_le_bytes()).unwrap();
    g.engine.write(d + 0x40, &[7u8; 16]).unwrap();
    g.engine.write(d + 0x80 + 5, &[0x5A]).unwrap();
    let top = g.stack;
    watch_all(&mut g.cpu, &[(d, d + 0x100), (top - 0x40, top + 0x40)]);
    // call [m]: reads the target, pushes the return address.
    assert_eq!(g.cpu.run(), Exit::Memory { pc: call, next: f });
    assert_eq!(events(&g.cpu), vec![(R, d, 8, f.to_le_bytes().to_vec()), (W, top - 8, 8, pop.to_le_bytes().to_vec())]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: ret, next: pop });
    assert_eq!(shape(&g.cpu), vec![(R, top - 8, 8)]);
    // pop [rsp+8] addresses with RSP after the pop.
    assert_eq!(g.cpu.run(), Exit::Memory { pc: pop, next: xlat });
    assert_eq!(shape(&g.cpu), vec![(R, top, 8), (W, top + 16, 8)]);
    let st = g.cpu.state_mut();
    (st.gpr[reg::RBX], st.gpr[reg::RAX]) = (d + 0x80, 5);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: xlat, next: cmpx });
    assert_eq!(events(&g.cpu), vec![(R, d + 0x85, 1, vec![0x5A])]);
    // A failed compare-exchange writes the old value back.
    let st = g.cpu.state_mut();
    (st.gpr[reg::RAX], st.gpr[reg::RDX]) = (0, 0);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: cmpx, next: jmp });
    assert_eq!(events(&g.cpu), vec![(R, d + 0x40, 16, vec![7; 16]), (W, d + 0x40, 16, vec![7; 16])]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: jmp, next: end });
    assert_eq!(events(&g.cpu), vec![(R, d + 8, 8, end.to_le_bytes().to_vec())]);
}

#[test]
fn x86_bound_iretd_and_descriptor_table_stores() {
    let mut g = guest(0x1330_0000, Mode::X86, |a, data| {
        let bound = label(a);
        a.bound(eax, qword_ptr(data as u32)).unwrap();
        let mut target = a.create_label();
        let iret = label(a);
        a.iretd().unwrap();
        a.set_label(&mut target).unwrap();
        a.sgdt(fword_ptr(data as u32 + 0x20)).unwrap();
        let smsw = label(a);
        a.smsw(word_ptr(data as u32 + 0x30)).unwrap();
        let end = label(a);
        a.int3().unwrap();
        vec![bound, iret, target, smsw, end]
    });
    let [bound, iret, target, smsw, end] = g.at[..] else { unreachable!() };
    let sgdt = target;
    let d = g.data;
    g.engine.write(d, &[0, 0, 0, 0, 0x10, 0, 0, 0]).unwrap();
    let top = g.stack;
    let mut frame = (target as u32).to_le_bytes().to_vec();
    frame.extend_from_slice(&0x23u32.to_le_bytes());
    frame.extend_from_slice(&0x202u32.to_le_bytes());
    g.engine.write(top, &frame).unwrap();
    g.cpu.state_mut().gpr[reg::RAX] = 5;
    watch_all(&mut g.cpu, &[(d, d + 0x40), (top - 0x20, top + 0x20)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: bound, next: iret });
    assert_eq!(shape(&g.cpu), vec![(R, d, 8)]);
    // A same-privilege IRETD pops EIP, CS and EFLAGS.
    assert_eq!(g.cpu.run(), Exit::Memory { pc: iret, next: target });
    assert_eq!(shape(&g.cpu), vec![(R, top, 4), (R, top + 4, 4), (R, top + 8, 4)]);
    // SGDT/SMSW run natively (a host with UMIP makes them fault, as for a native process).
    match g.cpu.run() {
        Exit::Memory { pc, next } => {
            assert_eq!((pc, next), (sgdt, smsw));
            assert_eq!(shape(&g.cpu), vec![(W, d + 0x20, 6)]);
            assert_eq!(g.cpu.run(), Exit::Memory { pc: smsw, next: end });
            assert_eq!(shape(&g.cpu), vec![(W, d + 0x30, 2)]);
        }
        Exit::Fault { pc, .. } => assert_eq!(pc, sgdt),
        e => panic!("{e:?}"),
    }
}

#[test]
fn fs_gs_loads_report_memory_then_the_segment_load_then_the_trap() {
    let mut g = guest(0x1334_0000, Mode::X64, |a, data| {
        let movfs = label(a);
        a.mov(fs, word_ptr(data + 0x10)).unwrap();
        let popgs = label(a);
        a.pop(gs).unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![movfs, popgs, end]
    });
    let [movfs, popgs, end] = g.at[..] else { unreachable!() };
    let d = g.data;
    g.engine.write(d + 0x10, &0x53u16.to_le_bytes()).unwrap();
    g.engine.write(g.stack, &0x2Bu64.to_le_bytes()).unwrap();
    watch_all(&mut g.cpu, &[(d, d + 0x20), (g.stack, g.stack + 8)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: movfs, next: popgs });
    assert_eq!(events(&g.cpu), vec![(R, d + 0x10, 2, 0x53u16.to_le_bytes().to_vec())]);
    assert_eq!(g.cpu.state().sel[4], 0x53, "the load completed");
    assert_eq!(g.cpu.run(), Exit::SegmentLoad { seg: Seg::Fs, selector: 0x53, pc: movfs, next: popgs });
    // pop gs under single-step: Memory, SegmentLoad, SingleStep.
    g.cpu.state_mut().rflags |= 0x100;
    assert_eq!(g.cpu.run(), Exit::Memory { pc: popgs, next: end });
    assert_eq!(g.cpu.memory_events().next().map(|e| (e.kind, e.addr)), Some((R, g.stack)));
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack + 8);
    assert_eq!(g.cpu.run(), Exit::SegmentLoad { seg: Seg::Gs, selector: 0x2B, pc: popgs, next: end });
    assert_eq!(g.cpu.run(), Exit::SingleStep { pc: popgs, next: end });
    assert_eq!(g.cpu.state().rip, end);
}

#[test]
fn a16_rep_counts_with_cx_and_keeps_the_high_half_of_ecx() {
    // 67 F3 A4: rep movsb with 16-bit addressing. CX = 0 (ECX's high half set): no iteration.
    let mut g = guest(0x1338_0000, Mode::X86, |a, _| {
        let movs = label(a);
        a.db(&[0x67, 0xF3, 0xA4]).unwrap();
        let end = label(a);
        a.int3().unwrap();
        vec![movs, end]
    });
    let [movs, end] = g.at[..] else { unreachable!() };
    g.cpu.state_mut().gpr[reg::RCX] = 0x1234_0000;
    watch_all(&mut g.cpu, &[(0x1_0000, 0x2_0000)]);
    assert!(matches!(g.cpu.run(), Exit::Interrupt { pc, .. } if pc == end));
    assert_eq!(g.cpu.state().gpr[reg::RCX], 0x1234_0000);
    // Single-stepped (one iteration per step, which tests CX itself).
    g.cpu.state_mut().rip = movs;
    g.cpu.state_mut().rflags |= 0x100;
    assert_eq!(g.cpu.run(), Exit::SingleStep { pc: movs, next: end });
    assert_eq!(g.cpu.state().gpr[reg::RCX], 0x1234_0000);
}

#[test]
fn a_rep_element_below_the_index_wrap_stays_contiguous() {
    // 67 66 F3 AB: rep stosw with 32-bit addressing in 64-bit mode. EDI = 0xFFFFFFFF: the element
    // is linear 0xFFFFFFFF and 0x1_0000_0000 (only the next element's index wraps).
    let mut g = guest(0x1344_0000, Mode::X64, |a, _| {
        let stos = label(a);
        a.db(&[0x67, 0x66, 0xF3, 0xAB]).unwrap();
        let end = label(a);
        a.int3().unwrap();
        vec![stos, end]
    });
    let [stos, end] = g.at[..] else { unreachable!() };
    g.engine.map(0xFFFF_F000, 0x2000, Prot::RW).unwrap();
    let st = g.cpu.state_mut();
    (st.gpr[reg::RDI], st.gpr[reg::RCX], st.gpr[reg::RAX]) = (0xFFFF_FFFF, 1, 0x1234);
    // Only the element's second byte is watched.
    g.cpu.set_memory_watch(W, &[(0x1_0000_0000, 0x1_0000_0001)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: stos, next: end });
    assert_eq!(events(&g.cpu), vec![(W, 0xFFFF_FFFF, 2, vec![0x34, 0x12])]);
    g.engine.unmap_range(0xFFFF_F000, 0x2000).unwrap();
}

#[test]
fn a_rep_reaching_watched_host_memory_is_refused_before_its_first_iteration() {
    // Host memory right above a guest page: map both, then unmap the upper one (external memory
    // stays the embedder's).
    let mut host = vec![0u8; 0x4000];
    let p = (host.as_mut_ptr() as u64 + 0xFFF) & !0xFFF;
    let mut g = guest(0x133C_0000, Mode::X64, |a, _| {
        let stos = label(a);
        a.rep().stosb().unwrap();
        a.syscall().unwrap();
        vec![stos]
    });
    let [stos] = g.at[..] else { unreachable!() };
    g.engine.map_external(p, 0x2000, Prot::RW).unwrap();
    g.engine.unmap_range(p + 0x1000, 0x1000).unwrap();
    let st = g.cpu.state_mut();
    (st.gpr[reg::RDI], st.gpr[reg::RCX], st.gpr[reg::RAX]) = (p + 0x1000 - 2, 4, 0xAA);
    g.cpu.set_memory_watch(W, &[(p + 0x1000, p + 0x1004)]);
    assert!(matches!(g.cpu.run(), Exit::Unsupported { pc, .. } if pc == stos));
    let st = g.cpu.state();
    assert_eq!((st.rip, st.gpr[reg::RDI], st.gpr[reg::RCX]), (stos, p + 0x1000 - 2, 4), "nothing ran");
    let off = (p - host.as_ptr() as u64) as usize;
    assert_eq!(&host[off + 0xFFE..off + 0x1004], &[0u8; 6]);
    g.engine.unmap_range(p, 0x1000).unwrap();
}

#[test]
fn a_watched_access_running_into_host_memory_is_refused_before_it_runs() {
    let mut host = vec![0u8; 0x4000];
    let p = (host.as_mut_ptr() as u64 + 0xFFF) & !0xFFF;
    let mut g = guest(0x1342_0000, Mode::X64, |a, _| {
        let load = label(a);
        a.mov(rax, qword_ptr(rdi)).unwrap();
        let store = label(a);
        a.mov(dword_ptr(rdi), eax).unwrap();
        let stos = label(a);
        a.rep().stosd().unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![load, store, stos, end]
    });
    let [load, store, stos, end] = g.at[..] else { unreachable!() };
    g.engine.map_external(p, 0x2000, Prot::RW).unwrap();
    g.engine.unmap_range(p + 0x1000, 0x1000).unwrap();
    // Only guest bytes are watched; each access starts in them and ends in host memory.
    g.cpu.set_memory_watch(R, &[(p + 0xFF0, p + 0x1000)]);
    g.cpu.set_memory_watch(W, &[(p + 0xFF0, p + 0x1000)]);
    for (at, count) in [(load, 0), (store, 0), (stos, 1)] {
        let st = g.cpu.state_mut();
        (st.rip, st.gpr[reg::RDI], st.gpr[reg::RCX], st.gpr[reg::RAX]) = (at, p + 0xFFE, count, 0x1122_3344);
        assert!(matches!(g.cpu.run(), Exit::Unsupported { pc, .. } if pc == at), "{at:#x}");
        let st = g.cpu.state();
        assert_eq!((st.rip, st.gpr[reg::RDI], st.gpr[reg::RAX]), (at, p + 0xFFE, 0x1122_3344), "nothing ran");
    }
    let off = (p - host.as_ptr() as u64) as usize;
    assert_eq!(&host[off + 0xFFE..off + 0x1002], &[0u8; 4]);

    // A watch on the last byte of the final guest element does not make the adjacent, unwatched
    // host element part of that access. The first store is reported and the second runs normally.
    g.cpu.set_memory_watch(R, &[]);
    g.cpu.set_memory_watch(W, &[(p + 0xFFF, p + 0x1000)]);
    let st = g.cpu.state_mut();
    (st.rip, st.gpr[reg::RDI], st.gpr[reg::RCX], st.gpr[reg::RAX]) = (stos, p + 0xFFC, 2, 0x1122_3344);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: stos, next: end });
    assert_eq!(events(&g.cpu), vec![(W, p + 0xFFC, 4, 0x1122_3344u32.to_le_bytes().to_vec())]);
    assert!(matches!(g.cpu.run(), Exit::Syscall { pc, .. } if pc == end));
    assert_eq!(&host[off + 0xFFC..off + 0x1004], &[0x44, 0x33, 0x22, 0x11, 0x44, 0x33, 0x22, 0x11]);
    g.engine.unmap_range(p, 0x1000).unwrap();
}

#[test]
fn xrstor_runs_under_the_epoch_and_avx_only_requests_include_mxcsr() {
    let mut g = guest(0x1340_0000, Mode::X64, |a, data| {
        let xs = label(a);
        a.xsave64(ptr(data + 0x1000)).unwrap();
        let xr = label(a);
        a.xrstor64(ptr(data + 0x1000)).unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![xs, xr, end]
    });
    let [xs, xr, end] = g.at[..] else { unreachable!() };
    let area = g.data + 0x1000;
    // Watching elsewhere: XRSTOR still runs alone (its layout is read under the epoch), silently.
    let st = g.cpu.state_mut();
    (st.gpr[reg::RAX], st.gpr[reg::RDX]) = (u64::from(u32::MAX), u64::from(u32::MAX));
    g.cpu.set_memory_watch(R, &[(g.data + 0x9000, g.data + 0x9008)]);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.stats.mem_steps, 1);
    // AVX only (RFBM = 4), standard form: MXCSR/MXCSR_MASK, the header, the AVX component.
    let avx = u64::from(core::arch::x86_64::__cpuid_count(0xD, 2).ebx);
    let st = g.cpu.state_mut();
    (st.rip, st.gpr[reg::RAX], st.gpr[reg::RDX]) = (xs, 4, 0);
    watch_all(&mut g.cpu, &[(area, area + 0x1000)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: xs, next: xr });
    assert_eq!(shape(&g.cpu), vec![(W, area + 24, 8), (W, area + 512, 64), (W, area + avx, 256)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: xr, next: end });
    assert_eq!(shape(&g.cpu), vec![(R, area + 24, 8), (R, area + 512, 64), (R, area + avx, 256)]);
}

#[test]
fn reporting_a_rep_in_parts_does_not_refire_its_hooks() {
    let mut g = guest(0x1344_0000, Mode::X64, |a, _| {
        let stos = label(a);
        a.rep().stosb().unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![stos, end]
    });
    let [stos, end] = g.at[..] else { unreachable!() };
    let st = g.cpu.state_mut();
    (st.gpr[reg::RDI], st.gpr[reg::RCX]) = (g.data, 9000);
    g.cpu.set_memory_watch(W, &[(g.data, g.data + 9000)]);
    g.cpu.set_global_exec_hook(true);
    g.cpu.set_block_hook(true);
    let mut seen = Vec::new();
    loop {
        match g.cpu.run() {
            Exit::Syscall { .. } => break,
            Exit::Memory { pc, next } => seen.push(("memory", pc, next)),
            Exit::Hook { pc } => seen.push(("hook", pc, 0)),
            Exit::Block { pc, .. } => seen.push(("block", pc, 0)),
            e => panic!("{e:?}"),
        }
    }
    assert_eq!(
        seen,
        vec![
            ("hook", stos, 0),
            ("block", stos, 0),
            ("memory", stos, stos),
            ("memory", stos, stos),
            ("memory", stos, end),
            ("hook", end, 0),
            ("block", end, 0),
        ]
    );
}

#[test]
fn unwatched_stack_and_string_instructions_stay_translated() {
    // A loop of call/ret, push/pop and a REP store, none of it touching the watched range.
    const ROUNDS: u64 = 100;
    let mut g = guest(0x1348_0000, Mode::X64, |a, data| {
        let mut top = a.create_label();
        let mut f = a.create_label();
        a.set_label(&mut top).unwrap();
        a.call(f).unwrap();
        a.push(rax).unwrap();
        a.pop(rax).unwrap();
        a.mov(ecx, 4).unwrap();
        a.mov(rdi, data + 0x800).unwrap();
        let stos = label(a);
        a.rep().stosb().unwrap();
        a.dec(r8).unwrap();
        a.jnz(top).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut f).unwrap();
        a.ret().unwrap();
        vec![stos]
    });
    g.cpu.state_mut().gpr[reg::R8] = ROUNDS;
    watch_all(&mut g.cpu, &[(g.data + 0x8000, g.data + 0x8008)]);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    let s = &g.cpu.stats;
    // Only the REP store leaves the translated code (its span is checked by the dispatcher); the
    // block continuing after it is translated once.
    assert_eq!((s.mem_watch_exits, s.mem_steps), (ROUNDS, 0));
    assert_eq!((s.unwatched_translated, s.unwatched_reused), (1, ROUNDS - 1));
    assert!(s.blocks_translated < 10, "{}", s.blocks_translated);
}

#[test]
fn x86_stack_accesses_are_watched_through_the_inline_check() {
    let mut g = guest(0x134C_0000, Mode::X86, |a, _| {
        let push = label(a);
        a.push(eax).unwrap();
        let call = label(a);
        let mut f = a.create_label();
        a.call(f).unwrap();
        let end = label(a);
        a.int3().unwrap();
        a.set_label(&mut f).unwrap();
        a.ret().unwrap();
        vec![push, call, end]
    });
    let [push, call, end] = g.at[..] else { unreachable!() };
    let top = g.stack;
    g.cpu.state_mut().gpr[reg::RAX] = 0x1122_3344;
    watch_all(&mut g.cpu, &[(top - 4, top)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: push, next: call });
    assert_eq!(events(&g.cpu), vec![(W, top - 4, 4, 0x1122_3344u32.to_le_bytes().to_vec())]);
    // call and ret use [esp-8], unwatched (on the watched page, so checked by the dispatcher).
    assert!(matches!(g.cpu.run(), Exit::Interrupt { pc, .. } if pc == end));
    assert_eq!(g.cpu.stats.mem_steps, 1);
}

#[test]
fn unplannable_masked_instructions_are_refused_only_where_they_may_touch_watched_memory() {
    if !std::arch::is_x86_feature_detected!("avx512f") {
        return;
    }
    // Masked arithmetic: its footprint is the whole operand (whether masked-off elements are
    // read isn't modeled); with an embedded broadcast, the one element.
    let mut g = guest(0x1350_0000, Mode::X64, |a, data| {
        let add = label(a);
        a.vaddps(zmm2.k1(), zmm1, zmmword_ptr(data)).unwrap();
        let bcst = label(a);
        a.vaddps(zmm3.k1(), zmm1, dword_bcst(data + 0x80)).unwrap();
        a.syscall().unwrap();
        vec![add, bcst]
    });
    let [add, bcst] = g.at[..] else { unreachable!() };
    let d = g.data;
    set_k(&mut g.cpu, 1, 1);
    // On the same pages, overlapping neither: both run.
    watch_all(&mut g.cpu, &[(d + 0x40, d + 0x80), (d + 0x84, d + 0x100)]);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.stats.mem_steps, 0);
    // Overlapping the operand past the one enabled element, or the broadcast element: refused
    // before running.
    for (pc, range) in [(add, (d + 0x3C, d + 0x40)), (bcst, (d + 0x83, d + 0x84))] {
        g.cpu.state_mut().rip = pc;
        watch_all(&mut g.cpu, &[range]);
        assert!(matches!(g.cpu.run(), Exit::Unsupported { pc: p, .. } if p == pc));
        assert_eq!(g.cpu.state().rip, pc);
    }
}
