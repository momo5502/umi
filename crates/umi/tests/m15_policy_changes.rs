//! Changing hooks and traps on a warm cache: only the affected translations change, and the
//! change takes effect at once. Addresses 0x0C00_0000..0x0C40_0000.

use iced_x86::code_asm::*;
use std::sync::Arc;
use umi::{reg, Engine, Exit, Prot, TrapInsn, Vcpu};

fn guest(base: u64, f: impl FnOnce(&mut CodeAssembler)) -> (Arc<Engine>, Vcpu) {
    let e = Engine::new().unwrap();
    e.map(base, 0x1_0000, Prot::RX).unwrap();
    e.map(base + 0x8_0000, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    f(&mut a);
    e.write(base, &a.assemble(base).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&e).unwrap();
    cpu.state_mut().gpr[reg::RSP] = base + 0x8_FF00;
    (e, cpu)
}

/// `mov eax, 7; syscall` at `at`, on a page of its own.
fn unrelated_block(e: &Engine, at: u64) -> u64 {
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(eax, 7).unwrap();
    a.syscall().unwrap();
    e.write(at, &a.assemble(at).unwrap()).unwrap();
    at
}

fn run_from(cpu: &mut Vcpu, pc: u64) -> Exit {
    cpu.state_mut().rip = pc;
    cpu.run()
}

#[test]
fn hooks_added_and_removed_on_a_warm_cache() {
    let base = 0x0C00_0000;
    let (_e, mut cpu) = guest(base, |a| {
        a.mov(eax, 1).unwrap();
        a.add(eax, 2).unwrap();
        a.syscall().unwrap();
    });
    let other = unrelated_block(&_e, base + 0x2000);
    assert!(matches!(run_from(&mut cpu, base), Exit::Syscall { .. }));
    assert!(matches!(run_from(&mut cpu, other), Exit::Syscall { .. }));
    let flushes = cpu.stats.cache_flushes;
    let translated = cpu.stats.blocks_translated;
    // A hook on the second instruction of an already translated block.
    let h = cpu.add_exec_hook(base + 5, base + 6);
    assert_eq!(run_from(&mut cpu, base), Exit::Hook { pc: base + 5 });
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RAX], 3);
    cpu.remove_exec_hook(h);
    assert!(matches!(run_from(&mut cpu, base), Exit::Syscall { .. }), "a removed hook no longer fires");
    let before = cpu.stats.blocks_translated;
    assert!(matches!(run_from(&mut cpu, other), Exit::Syscall { .. }));
    assert_eq!(cpu.stats.blocks_translated, before, "the unrelated block stayed translated");
    assert!(cpu.stats.blocks_translated > translated);
    // A large range (a whole image section) behaves the same.
    let h = cpu.add_exec_hook(base, base + 0x4000_0000);
    assert_eq!(run_from(&mut cpu, base), Exit::Hook { pc: base });
    cpu.remove_exec_hook(h);
    assert!(matches!(run_from(&mut cpu, base), Exit::Syscall { .. }));
    assert_eq!(cpu.stats.cache_flushes, flushes, "hook changes don't flush the cache");
}

#[test]
fn traps_toggled_on_a_warm_cache() {
    let base = 0x0C10_0000;
    let (_e, mut cpu) = guest(base, |a| {
        a.xor(eax, eax).unwrap();
        a.cpuid().unwrap();
        a.mov(ecx, 5).unwrap();
        a.syscall().unwrap();
    });
    let other = unrelated_block(&_e, base + 0x2000);
    assert!(matches!(run_from(&mut cpu, base), Exit::Syscall { .. }));
    assert!(matches!(run_from(&mut cpu, other), Exit::Syscall { .. }));
    let flushes = cpu.stats.cache_flushes;
    cpu.set_trap(TrapInsn::Cpuid, true);
    assert!(matches!(run_from(&mut cpu, base), Exit::Trap { insn: TrapInsn::Cpuid, .. }));
    let before = cpu.stats.blocks_translated;
    assert!(matches!(run_from(&mut cpu, other), Exit::Syscall { .. }));
    assert_eq!(cpu.stats.blocks_translated, before, "the block without cpuid stayed translated");
    cpu.set_trap(TrapInsn::Cpuid, false);
    assert!(matches!(run_from(&mut cpu, base), Exit::Syscall { .. }));
    assert_eq!(cpu.stats.cache_flushes, flushes, "trap changes don't flush the cache");
}

#[test]
fn empty_and_top_of_address_space_hook_ranges() {
    let base = 0x0C20_0000;
    let (_e, mut cpu) = guest(base, |a| {
        a.syscall().unwrap();
    });
    let a = cpu.add_exec_hook(u64::MAX, u64::MAX);
    let b = cpu.add_exec_hook(base + 0x10, base);
    let c = cpu.add_exec_hook(u64::MAX - 0x1000, u64::MAX);
    assert!(matches!(run_from(&mut cpu, base), Exit::Syscall { .. }));
    for h in [a, b, c] {
        cpu.remove_exec_hook(h);
    }
}

#[test]
fn removing_the_hook_that_just_fired_then_stopping_keeps_every_instruction() {
    let base = 0x0C30_0000;
    let (_e, mut cpu) = guest(base, |a| {
        // mov eax, 1; add eax, 1; add eax, 1; syscall (the short add encodings)
        a.db(&[0xB8, 0x01, 0x00, 0x00, 0x00, 0x83, 0xC0, 0x01, 0x83, 0xC0, 0x01, 0x0F, 0x05]).unwrap();
    });
    cpu.set_stoppable(true);
    let h = cpu.add_exec_hook(base + 5, base + 11);
    assert_eq!(run_from(&mut cpu, base), Exit::Hook { pc: base + 5 });
    assert_eq!(cpu.run(), Exit::Hook { pc: base + 8 });
    cpu.remove_exec_hook(h);
    cpu.stop_handle().stop();
    assert_eq!(cpu.run(), Exit::Stopped);
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RAX], 3);
}

#[test]
fn budget_changes_while_stoppable_preserve_exact_limits_and_stop_requests() {
    let base = 0x0C34_0000;
    let (_e, mut cpu) = guest(base, |a| {
        a.mov(eax, 1).unwrap();
        a.add(eax, 2).unwrap();
        a.syscall().unwrap();
    });
    cpu.set_stoppable(true);
    cpu.set_budget(Some(1));
    assert_eq!(run_from(&mut cpu, base), Exit::BudgetExhausted);
    assert_eq!(cpu.state().gpr[reg::RAX], 1);
    assert_eq!(cpu.budget_left(), Some(0));
    cpu.set_budget(None);
    cpu.set_budget(None);
    cpu.stop_handle().stop();
    assert_eq!(cpu.run(), Exit::Stopped);
    assert_eq!(cpu.state().gpr[reg::RAX], 1);
    cpu.set_stoppable(false);
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RAX], 3);
}
