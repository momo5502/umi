//! Memory hooks: `Exit::Memory` after an instruction whose data accesses overlap watched ranges,
//! with every watched access it made. Addresses 0x0FC0_0000..0x1000_0000.

use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use umi::{reg, Engine, Exit, MemAccess, Mode, Prot, Vcpu};

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    at: Vec<u64>,
    data: u64,
}

fn guest(base: u64, mode: Mode, emit: impl FnOnce(&mut CodeAssembler) -> Vec<CodeLabel>) -> Guest {
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1_0000, Prot::RX).unwrap();
    // Data, and the stack in its own mapping (it must stay writable for host exceptions).
    engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    engine.map(base + 0x2_0000, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(mode.bitness()).unwrap();
    let labels = emit(&mut a);
    let result = a.assemble_options(base, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(base, &result.inner.code_buffer).unwrap();
    let at = labels.iter().map(|l| result.label_ip(l).unwrap()).collect();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.set_mode(mode);
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = base + 0x2_FF00;
    cpu.state_mut().gpr[reg::RBX] = base + 0x1_0000;
    Guest { engine, cpu, at, data: base + 0x1_0000 }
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

const R: MemAccess = MemAccess::Read;
const W: MemAccess = MemAccess::Write;

#[test]
fn a_watched_read_is_reported_after_the_instruction_with_the_bytes_it_read() {
    let mut g = guest(0x0FC0_0000, Mode::X64, |a| {
        let first = label(a);
        a.mov(ecx, 5).unwrap();
        let load = label(a);
        a.mov(rax, qword_ptr(rbx + 8)).unwrap();
        let after = label(a);
        a.add(rax, rcx).unwrap();
        a.syscall().unwrap();
        vec![first, load, after]
    });
    let [first, load, after] = g.at[..] else { unreachable!() };
    g.engine.write(g.data + 8, &0x1122_3344_5566_7788u64.to_le_bytes()).unwrap();
    g.cpu.set_memory_watch(R, &[(g.data + 8, g.data + 16)]);
    // Cold, then warm.
    for _ in 0..3 {
        g.cpu.state_mut().rip = first;
        assert_eq!(g.cpu.run(), Exit::Memory { pc: load, next: after });
        assert_eq!(g.cpu.state().rip, load);
        assert_eq!(g.cpu.state().gpr[reg::RAX], 0x1122_3344_5566_7788, "the instruction completed");
        assert_eq!(g.cpu.state().gpr[reg::RCX], 5, "and the one before it");
        assert_eq!(events(&g.cpu), vec![(R, g.data + 8, 8, 0x1122_3344_5566_7788u64.to_le_bytes().to_vec())]);
        assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
        assert_eq!(g.cpu.state().gpr[reg::RAX], 0x1122_3344_5566_778D, "the block's tail ran once");
        assert_eq!(events(&g.cpu), vec![], "events last until the next run");
    }
    assert_eq!(g.cpu.stats.mem_steps, 3);
}

#[test]
fn a_watched_write_reports_the_committed_bytes_and_rmw_reports_read_then_write() {
    let mut g = guest(0x0FC4_0000, Mode::X64, |a| {
        let store = label(a);
        a.mov(dword_ptr(rbx), ecx).unwrap();
        let rmw = label(a);
        a.add(dword_ptr(rbx), 0x10).unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![store, rmw, end]
    });
    let [store, rmw, end] = g.at[..] else { unreachable!() };
    g.cpu.state_mut().gpr[reg::RCX] = 0xAABB_CCDD;
    g.cpu.set_memory_watch(W, &[(g.data, g.data + 4)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: store, next: rmw });
    assert_eq!(events(&g.cpu), vec![(W, g.data, 4, 0xAABB_CCDDu32.to_le_bytes().to_vec())]);
    // Only writes are watched: the RMW reports its write.
    assert_eq!(g.cpu.run(), Exit::Memory { pc: rmw, next: end });
    assert_eq!(events(&g.cpu), vec![(W, g.data, 4, 0xAABB_CCEDu32.to_le_bytes().to_vec())]);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    // Both kinds watched: read (old value) then write (new value).
    g.cpu.set_memory_watch(R, &[(g.data, g.data + 4)]);
    g.cpu.state_mut().rip = rmw;
    assert_eq!(g.cpu.run(), Exit::Memory { pc: rmw, next: end });
    assert_eq!(
        events(&g.cpu),
        vec![(R, g.data, 4, 0xAABB_CCEDu32.to_le_bytes().to_vec()), (W, g.data, 4, 0xAABB_CCFDu32.to_le_bytes().to_vec())]
    );
}

#[test]
fn overlap_reports_the_whole_access_and_misses_and_empty_ranges_do_not_fire() {
    let mut g = guest(0x0FC8_0000, Mode::X64, |a| {
        let first = label(a);
        a.mov(rax, qword_ptr(rbx + 0x100)).unwrap(); // same page as the watch, no overlap
        a.mov(rax, qword_ptr(rbx + 0x8000)).unwrap(); // another page
        let hit = label(a);
        a.mov(rax, qword_ptr(rbx + 0x1FC)).unwrap(); // overlaps the last byte of the range
        let end = label(a);
        a.syscall().unwrap();
        vec![first, hit, end]
    });
    let [first, hit, end] = g.at[..] else { unreachable!() };
    g.cpu.set_memory_watch(R, &[(g.data + 0x200, g.data + 0x200), (g.data + 0x1FF, g.data + 0x200)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: hit, next: end });
    assert_eq!(events(&g.cpu).iter().map(|e| (e.0, e.1, e.2)).collect::<Vec<_>>(), vec![(R, g.data + 0x1FC, 8)]);
    assert_eq!(g.cpu.stats.mem_steps, 1, "the same-page miss ran without being stepped");
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    // Only an empty range: nothing fires (and nothing is translated with checks).
    g.cpu.set_memory_watch(R, &[(g.data + 0x1FC, g.data + 0x1FC)]);
    g.cpu.state_mut().rip = first;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    // A range up to the top of the address space (too many pages for the table: every access is
    // checked by the dispatcher) catches the other page and the overlap, not the access below it.
    g.cpu.set_memory_watch(R, &[(g.data + 0x1FF, u64::MAX)]);
    g.cpu.state_mut().rip = first;
    assert_eq!(g.cpu.run(), Exit::Memory { pc: first + 7, next: hit });
    assert_eq!(g.cpu.run(), Exit::Memory { pc: hit, next: end });
    assert_eq!(g.cpu.run().pc(), Some(end));
}

#[test]
fn repeated_and_changed_watch_ranges_preserve_a_pending_memory_resume() {
    let mut g = guest(0x0FF8_0000, Mode::X64, |a| {
        let first = label(a);
        a.inc(dword_ptr(rbx)).unwrap();
        let second = label(a);
        a.inc(dword_ptr(rbx + 0x1000)).unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![first, second, end]
    });
    let [first, second, end] = g.at[..] else { unreachable!() };
    g.cpu.set_memory_watch(W, &[(g.data, g.data + 4)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: first, next: second });
    let first_events = events(&g.cpu);
    assert_eq!(first_events, vec![(W, g.data, 4, 1u32.to_le_bytes().to_vec())]);
    g.cpu.set_memory_watch(W, &[(g.data, g.data + 4), (9, 9), (10, 9)]);
    assert_eq!(events(&g.cpu), first_events);
    g.cpu.set_memory_watch(W, &[(g.data + 0x1000, g.data + 0x1004)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: second, next: end });
    assert_eq!(events(&g.cpu), vec![(W, g.data + 0x1000, 4, 1u32.to_le_bytes().to_vec())]);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    g.cpu.state_mut().rip = first;
    assert_eq!(g.cpu.run(), Exit::Memory { pc: second, next: end });
    assert_eq!(events(&g.cpu), vec![(W, g.data + 0x1000, 4, 2u32.to_le_bytes().to_vec())]);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    g.cpu.set_memory_watch(W, &[]);
    g.cpu.state_mut().rip = first;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    let mut first_value = [0; 4];
    g.engine.read(g.data, &mut first_value).unwrap();
    assert_eq!(u32::from_le_bytes(first_value), 3);
}

#[test]
fn the_callback_can_redirect_and_the_budget_counts_each_instruction_once() {
    let mut g = guest(0x0FCC_0000, Mode::X64, |a| {
        let first = label(a);
        a.inc(edx).unwrap();
        let load = label(a);
        a.mov(eax, dword_ptr(rbx)).unwrap();
        a.inc(edx).unwrap();
        a.inc(edx).unwrap();
        let end = label(a);
        a.syscall().unwrap();
        let other = label(a);
        a.mov(edx, 99).unwrap();
        a.syscall().unwrap();
        vec![first, load, end, other]
    });
    let [first, load, end, other] = g.at[..] else { unreachable!() };
    g.cpu.set_memory_watch(R, &[(g.data, g.data + 4)]);
    // Five guest instructions up to (not including) the syscall's completion: inc, mov, inc, inc,
    // syscall.
    g.cpu.set_budget(Some(5));
    assert_eq!(g.cpu.run(), Exit::Memory { pc: load, next: load + 2 });
    assert_eq!(g.cpu.budget_left(), Some(3));
    assert!(matches!(g.cpu.run(), Exit::Syscall { pc, .. } if pc == end));
    assert_eq!(g.cpu.state().gpr[reg::RDX], 3);
    assert_eq!(g.cpu.budget_left(), Some(0));
    // Redirect from the memory exit.
    g.cpu.set_budget(None);
    g.cpu.state_mut().rip = first;
    assert!(matches!(g.cpu.run(), Exit::Memory { .. }));
    g.cpu.state_mut().rip = other;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RDX], 99);
}

#[test]
fn a_faulting_watched_access_reports_nothing_and_refunds_the_instruction() {
    let mut g = guest(0x0FD0_0000, Mode::X64, |a| {
        let load = label(a);
        a.mov(rax, qword_ptr(rbx)).unwrap();
        a.syscall().unwrap();
        vec![load]
    });
    let [load] = g.at[..] else { unreachable!() };
    g.engine.protect(g.data, Prot::NONE).unwrap();
    g.cpu.set_memory_watch(R, &[(g.data, g.data + 8)]);
    g.cpu.set_budget(Some(10));
    let exit = g.cpu.run();
    assert!(matches!(exit, Exit::Fault { pc, .. } if pc == load), "{exit:?}");
    assert_eq!(events(&g.cpu), vec![]);
    assert_eq!(g.cpu.budget_left(), Some(10));
    // The epoch was released: the API still works, and the instruction can run once fixed.
    g.engine.protect(g.data, Prot::RW).unwrap();
    assert!(matches!(g.cpu.run(), Exit::Memory { pc, .. } if pc == load));
    assert_eq!(g.cpu.budget_left(), Some(9));
}

#[test]
fn segment_bases_x86_and_always_exit_classes() {
    // gs-relative: the event has the linear address.
    let mut g = guest(0x0FD4_0000, Mode::X64, |a| {
        let load = label(a);
        a.mov(rax, qword_ptr(rcx).gs()).unwrap();
        let push = label(a);
        a.push(qword_ptr(rbx)).unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![load, push, end]
    });
    let [load, push, end] = g.at[..] else { unreachable!() };
    g.cpu.state_mut().gs_base = g.data + 0x40;
    g.cpu.state_mut().gpr[reg::RCX] = 0x10;
    g.cpu.set_memory_watch(R, &[(g.data + 0x50, g.data + 0x51)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: load, next: push });
    assert_eq!(events(&g.cpu).iter().map(|e| (e.0, e.1, e.2)).collect::<Vec<_>>(), vec![(R, g.data + 0x50, 8)]);
    // push [m]: an implicit stack write next to the explicit read.
    let stack = g.cpu.state().gpr[reg::RSP];
    g.cpu.set_memory_watch(R, &[(g.data, g.data + 8)]);
    g.cpu.set_memory_watch(W, &[(stack - 8, stack)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: push, next: end });
    let ev: Vec<_> = events(&g.cpu).iter().map(|e| (e.0, e.1, e.2)).collect();
    assert_eq!(ev, vec![(R, g.data, 8), (W, stack - 8, 8)]);

    let mut g = guest(0x0FD8_0000, Mode::X86, |a| {
        let load = label(a);
        a.mov(eax, dword_ptr(ebx + 4)).unwrap();
        let movs = label(a);
        a.int3().unwrap();
        vec![load, movs]
    });
    let [load, movs] = g.at[..] else { unreachable!() };
    g.cpu.set_memory_watch(R, &[(g.data + 4, g.data + 8)]);
    assert_eq!(g.cpu.run(), Exit::Memory { pc: load, next: movs });
    assert_eq!(events(&g.cpu).iter().map(|e| (e.0, e.1, e.2)).collect::<Vec<_>>(), vec![(R, g.data + 4, 4)]);
    assert!(matches!(g.cpu.run(), Exit::Interrupt { pc, .. } if pc == movs));
}

#[test]
fn single_step_trap_follows_the_memory_exit() {
    let mut g = guest(0x0FDC_0000, Mode::X64, |a| {
        let load = label(a);
        a.mov(rax, qword_ptr(rbx)).unwrap();
        let next = label(a);
        a.syscall().unwrap();
        vec![load, next]
    });
    let [load, next] = g.at[..] else { unreachable!() };
    g.cpu.set_memory_watch(R, &[(g.data, g.data + 8)]);
    g.cpu.state_mut().rflags |= 0x100;
    assert_eq!(g.cpu.run(), Exit::Memory { pc: load, next });
    assert_eq!(g.cpu.run(), Exit::SingleStep { pc: load, next });
    assert_eq!(g.cpu.state().rip, next);
}

#[test]
fn two_vcpus_hitting_watches_while_another_thread_uses_the_api() {
    // Two vCPUs loop over watched stores on shared memory while a third thread keeps writing and
    // re-protecting other memory. Every watched store is reported exactly once and nobody hangs.
    let base = 0x0FE0_0000u64;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1_0000, Prot::RX).unwrap();
    engine.map(base + 0x1_0000, 0x3_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    let mut top = a.create_label();
    a.set_label(&mut top).unwrap();
    a.mov(dword_ptr(rbx), ecx).unwrap();
    a.add(rbx, 4).unwrap();
    a.dec(ecx).unwrap();
    a.jnz(top).unwrap();
    a.syscall().unwrap();
    let res = a.assemble(base).unwrap();
    engine.write(base, &res).unwrap();
    const N: u64 = 400;
    let done = Arc::new(AtomicBool::new(false));
    let runner = |slot: u64| {
        let engine = engine.clone();
        std::thread::spawn(move || {
            let data = base + 0x1_0000 + slot * 0x8000;
            let mut cpu = Vcpu::new(&engine).unwrap();
            cpu.state_mut().rip = base;
            cpu.state_mut().gpr[reg::RBX] = data;
            cpu.state_mut().gpr[reg::RCX] = N;
            cpu.state_mut().gpr[reg::RSP] = base + 0x3_FF00 - slot * 0x100;
            cpu.set_memory_watch(W, &[(data, data + 4 * N)]);
            let mut seen = 0;
            loop {
                match cpu.run() {
                    Exit::Memory { .. } => {
                        let ev = events(&cpu);
                        assert_eq!(ev.len(), 1);
                        assert_eq!(ev[0].1, data + seen * 4);
                        assert_eq!(ev[0].3, ((N - seen) as u32).to_le_bytes().to_vec());
                        seen += 1;
                    }
                    Exit::Syscall { .. } => break,
                    e => panic!("{e:?}"),
                }
            }
            seen
        })
    };
    let (v0, v1) = (runner(0), runner(1));
    let api = {
        let (engine, done) = (engine.clone(), done.clone());
        std::thread::spawn(move || {
            let mut n = 0u32;
            while !done.load(Ordering::Acquire) {
                engine.write(base + 0x2_0000, &n.to_le_bytes()).unwrap();
                engine.protect_range(base + 0x2_1000, 0x1000, if n.is_multiple_of(2) { Prot::R } else { Prot::RW }).unwrap();
                n += 1;
            }
            n
        })
    };
    assert_eq!(v0.join().unwrap(), N);
    assert_eq!(v1.join().unwrap(), N);
    done.store(true, Ordering::Release);
    assert!(api.join().unwrap() > 0);
}

#[test]
fn a_watched_store_into_its_own_block_retires_once() {
    // RWX code (checked): `inc dword [imm]` changes the immediate of the `mov` after it.
    let base = 0x0FE8_0000u64;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RWX).unwrap();
    engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    let mut imm = a.create_label();
    let inc = label(&mut a);
    a.inc(dword_ptr(imm)).unwrap();
    let mov = label(&mut a);
    a.db(&[0xB8]).unwrap(); // mov eax, imm32
    a.set_label(&mut imm).unwrap();
    a.dd(&[7]).unwrap();
    a.syscall().unwrap();
    let res = a.assemble_options(base, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(base, &res.inner.code_buffer).unwrap();
    let (inc, mov, imm) = (res.label_ip(&inc).unwrap(), res.label_ip(&mov).unwrap(), res.label_ip(&imm).unwrap());
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = inc;
    cpu.state_mut().gpr[reg::RSP] = base + 0x1_FF00;
    cpu.set_memory_watch(R, &[(imm, imm + 4)]);
    cpu.set_memory_watch(W, &[(imm, imm + 4)]);
    cpu.set_budget(Some(100));
    assert_eq!(cpu.run(), Exit::Memory { pc: inc, next: mov });
    assert_eq!(events(&cpu), vec![(R, imm, 4, 7u32.to_le_bytes().to_vec()), (W, imm, 4, 8u32.to_le_bytes().to_vec())]);
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RAX], 8, "the changed code ran");
    let mut now = [0u8; 4];
    engine.read(imm, &mut now).unwrap();
    assert_eq!(u32::from_le_bytes(now), 8, "the store retired once");
    assert_eq!(cpu.stats.mem_steps, 1);
    assert_eq!(cpu.budget_left(), Some(97), "inc, mov, syscall");
}

#[test]
fn always_exit_classes_keep_the_logical_block_for_block_hooks() {
    let mut g = guest(0x0FEC_0000, Mode::X64, |a| {
        let first = label(a);
        a.mov(edx, 1).unwrap();
        let push = label(a);
        a.push(qword_ptr(rbx)).unwrap();
        let after = label(a);
        a.add(edx, 2).unwrap();
        a.syscall().unwrap();
        let end = label(a);
        a.int3().unwrap();
        vec![first, push, after, end]
    });
    let [first, push, after, end] = g.at[..] else { unreachable!() };
    g.cpu.set_memory_watch(R, &[(g.data, g.data + 8)]);
    g.cpu.set_block_hook(true);
    for _ in 0..2 {
        g.cpu.state_mut().rip = first;
        assert_eq!(g.cpu.run(), Exit::Block { pc: first, size: (end - first) as u32, insns: 4 });
        assert_eq!(g.cpu.run(), Exit::Memory { pc: push, next: after });
        assert!(matches!(g.cpu.run(), Exit::Syscall { .. }), "no block at the continuation");
        assert_eq!(g.cpu.state().gpr[reg::RDX], 3);
    }
    // A block hook enabled from the memory exit reports the continuation.
    g.cpu.set_block_hook(false);
    g.cpu.state_mut().rip = first;
    assert_eq!(g.cpu.run(), Exit::Memory { pc: push, next: after });
    g.cpu.set_block_hook(true);
    assert_eq!(g.cpu.run(), Exit::Block { pc: after, size: (end - after) as u32, insns: 2 });
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
}

#[test]
fn the_single_step_trap_is_owed_after_a_redirect() {
    let mut g = guest(0x0FF0_0000, Mode::X64, |a| {
        let load = label(a);
        a.mov(rax, qword_ptr(rbx)).unwrap();
        let next = label(a);
        a.syscall().unwrap();
        let other = label(a);
        a.nop().unwrap();
        a.syscall().unwrap();
        vec![load, next, other]
    });
    let [load, next, other] = g.at[..] else { unreachable!() };
    g.cpu.set_memory_watch(R, &[(g.data, g.data + 8)]);
    g.cpu.state_mut().rflags |= 0x100;
    assert_eq!(g.cpu.run(), Exit::Memory { pc: load, next });
    g.cpu.state_mut().rip = other;
    assert_eq!(g.cpu.run(), Exit::SingleStep { pc: load, next: other });
    assert_eq!(g.cpu.state().rip, other, "the target hasn't run yet");
    assert_eq!(g.cpu.run(), Exit::SingleStep { pc: other, next: other + 1 });
}

#[test]
fn watched_host_memory_outside_guest_mappings_is_refused_before_it_runs() {
    // Writable host data the guest can reach natively but the engine can't capture.
    let mut host = vec![0x5Au8; 64];
    let at = host.as_mut_ptr() as u64;
    let mut g = guest(0x0FF4_0000, Mode::X64, |a| {
        let load = label(a);
        a.mov(rax, qword_ptr(rbx)).unwrap();
        let store = label(a);
        a.mov(qword_ptr(rbx), rcx).unwrap();
        a.syscall().unwrap();
        vec![load, store]
    });
    let [load, store] = g.at[..] else { unreachable!() };
    g.cpu.state_mut().gpr[reg::RBX] = at;
    g.cpu.state_mut().gpr[reg::RCX] = 0x1111;
    g.cpu.set_budget(Some(10));
    g.cpu.set_memory_watch(R, &[(at, at + 8)]);
    assert!(matches!(g.cpu.run(), Exit::Unsupported { pc, .. } if pc == load));
    assert_eq!((g.cpu.state().rip, g.cpu.state().gpr[reg::RAX]), (load, 0), "nothing ran");
    assert_eq!(g.cpu.budget_left(), Some(10));
    // A watched write to it: refused, and the host bytes are untouched.
    g.cpu.set_memory_watch(R, &[]);
    g.cpu.set_memory_watch(W, &[(at, at + 8)]);
    g.cpu.state_mut().rip = store;
    assert!(matches!(g.cpu.run(), Exit::Unsupported { pc, .. } if pc == store));
    assert_eq!(g.cpu.state().rip, store);
    assert_eq!(host, vec![0x5Au8; 64]);
    assert_eq!(g.cpu.stats.mem_steps, 0);
    // The epoch was released: the API still works.
    g.engine.write(g.data, &[1]).unwrap();
}
