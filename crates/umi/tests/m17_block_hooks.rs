//! Basic-block hooks: `Exit::Block` before every guest block that executes, whatever way it is
//! entered, with its size and instruction count. Addresses 0x0F80_0000..0x0FBC_0000.

use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::Arc;
use umi::{reg, Engine, Exit, Mode, Prot, Vcpu};

struct Guest {
    _engine: Arc<Engine>,
    cpu: Vcpu,
    /// Addresses of the labels the code was assembled with.
    at: Vec<u64>,
}

fn guest(base: u64, mode: Mode, emit: impl FnOnce(&mut CodeAssembler) -> Vec<CodeLabel>) -> Guest {
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1_0000, Prot::RX).unwrap();
    engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(mode.bitness()).unwrap();
    let labels = emit(&mut a);
    let result = a.assemble_options(base, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(base, &result.inner.code_buffer).unwrap();
    let at = labels.iter().map(|l| result.label_ip(l).unwrap()).collect();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.set_mode(mode);
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = base + 0x1_FF00;
    Guest { _engine: engine, cpu, at }
}

fn label(a: &mut CodeAssembler) -> CodeLabel {
    let mut l = a.create_label();
    a.set_label(&mut l).unwrap();
    l
}

/// `mov eax, 1 ; jmp next ; next: add eax, 2 ; syscall ; end:`
fn two_blocks(base: u64) -> Guest {
    guest(base, Mode::X64, |a| {
        let mut next = a.create_label();
        let first = label(a);
        a.mov(eax, 1).unwrap();
        a.jmp(next).unwrap();
        a.set_label(&mut next).unwrap();
        a.add(eax, 2).unwrap();
        a.syscall().unwrap();
        let end = label(a);
        a.int3().unwrap();
        vec![first, next, end]
    })
}

#[test]
fn coverage_rearms_hot_blocks_and_preserves_guest_state() {
    let mut g = guest(0x0FBE_0000, Mode::X64, |a| {
        let first = label(a);
        a.mov(ecx, 5).unwrap();
        let loop_pc = label(a);
        a.sub(ecx, 1).unwrap();
        a.jne(loop_pc).unwrap();
        let end = label(a);
        a.syscall().unwrap();
        vec![first, loop_pc, end]
    });
    let [first, loop_pc, end] = g.at[..] else { unreachable!() };
    g.cpu.set_coverage_ranges(&[(first, end + 2)]);
    for _ in 0..2 {
        g.cpu.state_mut().rip = first;
        g.cpu.state_mut().rflags = 0x246;
        assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
        assert_eq!(g.cpu.state().rflags, 0x246);
        assert_eq!(g.cpu.take_coverage_hits(), vec![first, loop_pc, end]);
        assert!(g.cpu.take_coverage_hits().is_empty());
    }
}

#[test]
fn coverage_survives_flush_and_dynamic_range_changes() {
    let mut g = two_blocks(0x0FC0_0000);
    let [first, next, _] = g.at[..] else { unreachable!() };
    g.cpu.set_coverage_ranges(&[(first, next)]);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.take_coverage_hits(), vec![first]);
    g.cpu.flush();
    g.cpu.state_mut().rip = first;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.take_coverage_hits(), vec![first]);
    g.cpu.set_coverage_ranges(&[(next, next + 16)]);
    g.cpu.state_mut().rip = first;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.take_coverage_hits(), vec![next]);
}

#[test]
fn coverage_tracks_retranslated_blocks_and_redirected_hooks() {
    let mut g = two_blocks(0x0FC2_0000);
    let [first, next, _] = g.at[..] else { unreachable!() };
    g.cpu.set_coverage_ranges(&[(first, next + 16)]);
    g.cpu.set_block_hook(true);
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == first));
    g.cpu.state_mut().rip = next;
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == next));
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.take_coverage_hits(), vec![next]);
    g.cpu.set_block_hook(false);
    g._engine.write(first, &[0xB8, 0x07, 0, 0, 0]).unwrap();
    g.cpu.state_mut().rip = first;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 9);
    assert_eq!(g.cpu.take_coverage_hits(), vec![first, next]);
    assert_eq!(g.cpu.coverage_slot_count(), 2);
    g.cpu.flush();
    g.cpu.state_mut().rip = first;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.take_coverage_hits(), vec![first, next]);
    assert_eq!(g.cpu.coverage_slot_count(), 2);
}

#[test]
fn x86_coverage_writes_a_low_slot_without_changing_guest_state() {
    let mut g = guest(0x0FC4_0000, Mode::X86, |a| {
        let first = label(a);
        a.mov(eax, 7).unwrap();
        a.sysenter().unwrap();
        vec![first]
    });
    let first = g.at[0];
    g.cpu.set_coverage_ranges(&[(first, first + 16)]);
    g.cpu.state_mut().rflags = 0x246;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 7);
    assert_eq!(g.cpu.state().rflags, 0x246);
    assert_eq!(g.cpu.take_coverage_hits(), vec![first]);
}

#[test]
fn every_executed_block_is_reported_once_with_its_extent() {
    let mut g = two_blocks(0x0F80_0000);
    let [first, next, end] = g.at[..] else { unreachable!() };
    g.cpu.set_block_hook(true);
    // Cold, then warm: once the jump is linked, the hook still fires.
    for _ in 0..3 {
        g.cpu.state_mut().rip = first;
        g.cpu.state_mut().gpr[reg::RAX] = 0;
        assert_eq!(g.cpu.run(), Exit::Block { pc: first, size: (next - first) as u32, insns: 2 });
        assert_eq!(g.cpu.state().rip, first);
        assert_eq!(g.cpu.state().gpr[reg::RAX], 0, "the block hasn't run yet");
        assert_eq!(g.cpu.run(), Exit::Block { pc: next, size: (end - next) as u32, insns: 2 });
        assert_eq!(g.cpu.state().gpr[reg::RAX], 1);
        assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
        assert_eq!(g.cpu.state().gpr[reg::RAX], 3);
    }
    assert!(g.cpu.stats.links_patched > 0);
    assert_eq!(g.cpu.stats.block_hook_exits, 6);
}

#[test]
fn indirect_branches_do_not_bypass_the_hook() {
    let mut g = guest(0x0F84_0000, Mode::X64, |a| {
        let mut target = a.create_label();
        let first = label(a);
        a.lea(rcx, ptr(target)).unwrap();
        a.jmp(rcx).unwrap();
        a.set_label(&mut target).unwrap();
        a.inc(eax).unwrap();
        a.syscall().unwrap();
        vec![first, target]
    });
    let [first, target] = g.at[..] else { unreachable!() };
    g.cpu.set_block_hook(true);
    // Warm IBL entries are taken from the second round on.
    for round in 1..=3 {
        g.cpu.state_mut().rip = first;
        assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == first));
        assert!(matches!(g.cpu.run(), Exit::Block { pc, insns: 2, .. } if pc == target));
        assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
        assert_eq!(g.cpu.state().gpr[reg::RAX], round);
    }
}

#[test]
fn moving_rip_in_the_hook_redirects_execution() {
    let mut g = two_blocks(0x0F88_0000);
    let [first, next, _] = g.at[..] else { unreachable!() };
    g.cpu.set_budget(Some(100));
    g.cpu.set_block_hook(true);
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == first));
    g.cpu.state_mut().rip = next;
    // The redirected-to block is reported in turn; the first block never runs.
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == next));
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 2);
    // Only the instructions that ran were charged.
    g.cpu.set_block_hook(false);
    g.cpu.state_mut().rip = first;
    let mut ran = 0;
    loop {
        match g.cpu.run() {
            Exit::BudgetExhausted => break,
            Exit::Syscall { .. } => {
                ran += 1;
                g.cpu.state_mut().rip = first;
            }
            e => panic!("unexpected {e:?}"),
        }
    }
    // 2 charged above (the redirected block's charge was given back), 4 per round after that: 24
    // rounds, then the first block of a 25th, which ends at `next` with the budget used up.
    assert_eq!(ran, 24);
    assert_eq!(g.cpu.state().rip, next);
}

#[test]
fn turning_hooks_off_or_flushing_in_the_hook_runs_the_block_once() {
    let mut g = two_blocks(0x0F8C_0000);
    let [first, next, _] = g.at[..] else { unreachable!() };
    g.cpu.set_block_hook(true);
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == first));
    g.cpu.flush();
    // Not reported again: the block was already reported.
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == next));
    g.cpu.set_block_hook(false);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 3);
}

#[test]
fn a_block_that_uses_the_whole_budget_still_runs() {
    let mut g = guest(0x0F90_0000, Mode::X64, |a| {
        let first = label(a);
        a.mov(eax, 1).unwrap();
        a.add(eax, 2).unwrap();
        a.syscall().unwrap();
        vec![first]
    });
    let first = g.at[0];
    g.cpu.set_block_hook(true);
    g.cpu.set_budget(Some(3));
    assert!(matches!(g.cpu.run(), Exit::Block { pc, insns: 3, .. } if pc == first));
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 3);
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
}

#[test]
fn a_block_cut_short_by_the_budget_reports_what_runs() {
    let mut g = guest(0x0F94_0000, Mode::X64, |a| {
        let first = label(a);
        a.mov(eax, 1).unwrap();
        a.add(eax, 2).unwrap();
        let last = label(a);
        a.syscall().unwrap();
        vec![first, last]
    });
    let [first, last] = g.at[..] else { unreachable!() };
    g.cpu.set_block_hook(true);
    g.cpu.set_budget(Some(2));
    assert_eq!(g.cpu.run(), Exit::Block { pc: first, size: (last - first) as u32, insns: 2 });
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().rip, last);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 3);
    assert_eq!(g.cpu.stats.block_hook_exits, 1);
}

#[test]
fn an_execution_hook_fires_before_the_block_hook() {
    let mut g = two_blocks(0x0F98_0000);
    let [first, next, _] = g.at[..] else { unreachable!() };
    g.cpu.set_block_hook(true);
    let h = g.cpu.add_exec_hook(next, next + 1);
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == first));
    assert_eq!(g.cpu.run(), Exit::Hook { pc: next });
    assert!(matches!(g.cpu.run(), Exit::Block { pc, insns: 2, .. } if pc == next));
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 3);
    g.cpu.remove_exec_hook(h);
}

#[test]
fn no_block_hook_means_no_block_exits() {
    let mut g = two_blocks(0x0F9C_0000);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    g.cpu.state_mut().rip = g.at[0];
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.stats.block_hook_exits, 0);
}

#[test]
fn x86_blocks_resume_after_their_hook() {
    let mut g = guest(0x0FA0_0000, Mode::X86, |a| {
        let mut next = a.create_label();
        let first = label(a);
        a.mov(eax, 1).unwrap();
        a.jmp(next).unwrap();
        a.set_label(&mut next).unwrap();
        a.add(eax, 2).unwrap();
        a.int3().unwrap();
        vec![first, next]
    });
    let [first, next] = g.at[..] else { unreachable!() };
    g.cpu.set_block_hook(true);
    assert!(matches!(g.cpu.run(), Exit::Block { pc, insns: 2, .. } if pc == first));
    assert!(matches!(g.cpu.run(), Exit::Block { pc, insns: 2, .. } if pc == next));
    assert!(matches!(g.cpu.run(), Exit::Interrupt { vector: 3, .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX] as u32, 3);
}

#[test]
fn code_changed_on_a_writable_page_while_the_hook_ran_is_not_resumed_stale() {
    let base = 0x0FA4_0000;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RWX).unwrap();
    engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(eax, 1).unwrap();
    a.syscall().unwrap();
    engine.write(base, &a.assemble(base).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = base + 0x1_FF00;
    cpu.set_block_hook(true);
    assert!(matches!(cpu.run(), Exit::Block { pc, insns: 2, .. } if pc == base));
    // What another vCPU's store would do: change the imm32 of `mov eax, 1` without any
    // invalidation (the page is guest-writable code, which checks its own source).
    // SAFETY: the page is mapped RWX at its guest address.
    unsafe { core::ptr::write_unaligned((base + 1) as *mut u32, 5) };
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RAX], 5);
}

#[test]
fn an_execution_hook_added_in_the_block_hook_fires_before_the_block_runs() {
    let mut g = two_blocks(0x0FA8_0000);
    let [first, next, _] = g.at[..] else { unreachable!() };
    g.cpu.set_block_hook(true);
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == first));
    let h = g.cpu.add_exec_hook(first, first + 1);
    assert_eq!(g.cpu.run(), Exit::Hook { pc: first });
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0, "nothing of the block retired before its hook");
    // The block was already reported: it runs without a second report.
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == next));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1);
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 3);
    assert_eq!(g.cpu.stats.block_hook_exits, 2);
    g.cpu.remove_exec_hook(h);
}

#[test]
fn a_global_execution_hook_turned_on_in_the_block_hook_fires_at_once() {
    let mut g = two_blocks(0x0FAC_0000);
    let first = g.at[0];
    g.cpu.set_block_hook(true);
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == first));
    g.cpu.set_global_exec_hook(true);
    assert_eq!(g.cpu.run(), Exit::Hook { pc: first });
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0);
    assert_eq!(g.cpu.run(), Exit::Hook { pc: first + 5 });
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1);
    assert_eq!(g.cpu.stats.block_hook_exits, 1);
}

#[test]
fn a_zero_budget_set_in_the_block_hook_stops_before_the_block() {
    let mut g = two_blocks(0x0FB0_0000);
    let first = g.at[0];
    g.cpu.set_budget(Some(100));
    g.cpu.set_block_hook(true);
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc == first));
    g.cpu.set_budget(Some(0));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().rip, first);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0, "no instruction retired");
    // With budget again, the block runs without a second report.
    g.cpu.set_budget(Some(100));
    assert!(matches!(g.cpu.run(), Exit::Block { pc, .. } if pc != first));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1);
    assert_eq!(g.cpu.stats.block_hook_exits, 2);
}

#[test]
fn reapplying_the_same_budget_in_the_block_hook_recharges_the_block() {
    let mut g = guest(0x0FBA_0000, Mode::X64, |a| {
        let first = label(a);
        a.mov(eax, 1).unwrap();
        a.add(eax, 2).unwrap();
        a.syscall().unwrap();
        vec![first]
    });
    let first = g.at[0];
    g.cpu.set_budget(Some(3));
    g.cpu.set_block_hook(true);
    assert!(matches!(g.cpu.run(), Exit::Block { pc, insns: 3, .. } if pc == first));
    assert_eq!(g.cpu.budget_left(), Some(0));
    g.cpu.set_budget(Some(0));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().rip, first);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0);
    g.cpu.set_budget(Some(3));
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 3);
    assert_eq!(g.cpu.budget_left(), Some(0));
    assert_eq!(g.cpu.stats.block_hook_exits, 1);
}

#[test]
fn a_smaller_budget_set_in_the_block_hook_is_kept_exactly() {
    let mut g = guest(0x0FB4_0000, Mode::X64, |a| {
        let first = label(a);
        a.mov(eax, 1).unwrap();
        let second = label(a);
        a.add(eax, 2).unwrap();
        a.syscall().unwrap();
        vec![first, second]
    });
    let [first, second] = g.at[..] else { unreachable!() };
    g.cpu.set_budget(Some(100));
    g.cpu.set_block_hook(true);
    assert!(matches!(g.cpu.run(), Exit::Block { pc, insns: 3, .. } if pc == first));
    g.cpu.set_budget(Some(1));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().rip, second);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1, "exactly one instruction retired");
    assert_eq!(g.cpu.stats.block_hook_exits, 1, "no second report for the same block");
}

#[test]
fn a_smaller_budget_after_both_hooks_fired_repeats_neither() {
    let mut g = guest(0x0FB8_0000, Mode::X64, |a| {
        let first = label(a);
        a.mov(eax, 1).unwrap();
        let second = label(a);
        a.add(eax, 2).unwrap();
        a.syscall().unwrap();
        vec![first, second]
    });
    let [first, second] = g.at[..] else { unreachable!() };
    g.cpu.set_budget(Some(100));
    g.cpu.set_block_hook(true);
    let h = g.cpu.add_exec_hook(first, first + 1);
    assert_eq!(g.cpu.run(), Exit::Hook { pc: first });
    assert!(matches!(g.cpu.run(), Exit::Block { pc, insns: 3, .. } if pc == first));
    g.cpu.set_budget(Some(1));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().rip, second);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1, "exactly one instruction retired");
    assert_eq!(g.cpu.stats.block_hook_exits, 1);
    g.cpu.remove_exec_hook(h);
}
