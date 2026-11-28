//! P1 M4: control layer. Exact instruction budget, execution hooks (range and global), trapped
//! instructions, and async stop. Ranges 0x0700_0000..0x07F0_0000.

use iced_x86::code_asm::*;
use std::sync::Arc;
use umi::{reg, Engine, Exit, Fault, Mode, Prot, TrapInsn, Vcpu};

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    code: u64,
}

fn guest(base: u64, bits: u32, f: impl FnOnce(&mut CodeAssembler)) -> Guest {
    let engine = Engine::new().expect("engine");
    let (code, data, stack) = (base, base + 0x1_0000, base + 0x2_0000);
    engine.map(code, 0x1_0000, Prot::RX).unwrap();
    engine.map(data, 0x1_0000, Prot::RW).unwrap();
    engine.map(stack, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(bits).unwrap();
    f(&mut a);
    engine.write(code, &a.assemble(code).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    if bits == 32 {
        cpu.set_mode(Mode::X86);
    }
    cpu.state_mut().rip = code;
    cpu.state_mut().gpr[reg::RSP] = stack + 0xFF00;
    Guest { engine, cpu, code }
}

/// A counting loop: each iteration is `add rax,1 ; dec ecx ; jnz` (3 instructions).
fn counting_loop(a: &mut CodeAssembler) {
    let mut top = a.create_label();
    a.xor(eax, eax).unwrap(); // 1
    a.mov(ecx, 1_000_000).unwrap(); // 2
    a.set_label(&mut top).unwrap();
    a.add(rax, 1).unwrap();
    a.dec(ecx).unwrap();
    a.jnz(top).unwrap();
    a.syscall().unwrap();
}

#[test]
fn budget_is_exact() {
    for budget in [1u64, 2, 3, 4, 5, 7, 100, 1001, 30_001] {
        let mut g = guest(0x0700_0000, 64, counting_loop);
        g.cpu.set_budget(Some(budget));
        assert_eq!(g.cpu.run(), Exit::BudgetExhausted, "budget {budget}");
        assert_eq!(g.cpu.budget_left(), Some(0));
        // Executed `budget` instructions: 2 setup instructions, then 3 per iteration.
        let body = budget.saturating_sub(2);
        let iters = body / 3;
        let rem = body % 3;
        let want = iters + u64::from(rem >= 1);
        assert_eq!(g.cpu.state().gpr[reg::RAX], if budget >= 2 { want } else { 0 }, "budget {budget}");
        // More budget continues exactly where it stopped.
        g.cpu.set_budget(Some(3));
        assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
        g.cpu.set_budget(None);
        assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
        assert_eq!(g.cpu.state().gpr[reg::RAX], 1_000_000);
    }
}

#[test]
fn budget_counts_exits_and_refunds_faults() {
    let mut g = guest(0x0710_0000, 64, |a| {
        a.mov(eax, 1).unwrap();
        a.syscall().unwrap(); // 2 instructions
        a.mov(rbx, qword_ptr(rsi)).unwrap(); // faults: not retired
        a.nop().unwrap();
    });
    g.cpu.set_budget(Some(10));
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.budget_left(), Some(8));
    g.cpu.state_mut().gpr[reg::RSI] = 0x0718_0000;
    assert!(matches!(g.cpu.run(), Exit::Fault { fault: Fault::Access { .. }, .. }));
    assert_eq!(g.cpu.budget_left(), Some(8), "the faulting and following instructions are refunded");
}

#[test]
fn budget_in_x86_mode() {
    let mut g = guest(0x0720_0000, 32, |a| {
        let mut top = a.create_label();
        a.xor(eax, eax).unwrap();
        a.mov(ecx, 1000).unwrap();
        a.set_label(&mut top).unwrap();
        a.inc(eax).unwrap();
        a.loop_(top).unwrap();
        a.sysenter().unwrap();
    });
    g.cpu.set_budget(Some(2 + 2 * 10 + 1));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().gpr[reg::RAX] as u32, 11);
}

#[test]
fn exec_hooks_fire_once_per_execution() {
    let mut g = guest(0x0730_0000, 64, |a| {
        let mut top = a.create_label();
        a.xor(eax, eax).unwrap();
        a.mov(ecx, 5).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(rax, 1).unwrap(); // hooked
        a.dec(ecx).unwrap();
        a.jnz(top).unwrap();
        a.syscall().unwrap();
    });
    let hooked = g.code + 7;
    let id = g.cpu.add_exec_hook(hooked, hooked + 1);
    let mut hits = 0;
    loop {
        match g.cpu.run() {
            Exit::Hook { pc } => {
                assert_eq!(pc, hooked);
                assert_eq!(g.cpu.state().rip, hooked);
                assert_eq!(g.cpu.state().gpr[reg::RAX], hits, "hook fires before the instruction");
                hits += 1;
                if hits == 3 {
                    g.cpu.remove_exec_hook(id); // removal from the hook exit
                }
            }
            Exit::Syscall { .. } => break,
            e => panic!("{e:?}"),
        }
    }
    assert_eq!(hits, 3);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 5);
}

#[test]
fn global_hook_sees_every_instruction_in_order() {
    let mut g = guest(0x0740_0000, 64, |a| {
        let mut f = a.create_label();
        a.mov(eax, 1).unwrap();
        a.call(f).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut f).unwrap();
        a.add(eax, 1).unwrap();
        a.ret().unwrap();
    });
    g.cpu.set_global_exec_hook(true);
    let mut pcs = Vec::new();
    loop {
        match g.cpu.run() {
            Exit::Hook { pc } => pcs.push(pc - g.code),
            Exit::Syscall { .. } => break,
            e => panic!("{e:?}"),
        }
    }
    // mov(5) call(5) -> f: add eax,imm32 (5) ret(1) -> syscall
    assert_eq!(pcs, vec![0, 5, 12, 17, 10]);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 2);
}

#[test]
fn trapped_instructions() {
    let mut g = guest(0x0750_0000, 64, |a| {
        a.mov(eax, 0).unwrap();
        a.cpuid().unwrap();
        a.rdtsc().unwrap();
        a.syscall().unwrap();
    });
    g.cpu.set_trap(TrapInsn::Cpuid, true);
    g.cpu.set_trap(TrapInsn::Rdtsc, true);
    match g.cpu.run() {
        Exit::Trap { insn: TrapInsn::Cpuid, pc, next } => {
            assert_eq!(pc, g.code + 5);
            assert_eq!(g.cpu.state().rip, next);
        }
        e => panic!("{e:?}"),
    }
    g.cpu.state_mut().gpr[reg::RBX] = 0x756E_6547; // the embedder emulates cpuid
    match g.cpu.run() {
        Exit::Trap { insn: TrapInsn::Rdtsc, .. } => {}
        e => panic!("{e:?}"),
    }
    g.cpu.state_mut().gpr[reg::RAX] = 1234;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RBX], 0x756E_6547);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1234);
}

#[test]
fn async_stop_interrupts_a_linked_loop() {
    let mut g = guest(0x0760_0000, 64, |a| {
        let mut top = a.create_label();
        a.xor(eax, eax).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(rax, 1).unwrap();
        a.jmp(top).unwrap(); // infinite
    });
    g.cpu.set_stoppable(true);
    let h = g.cpu.stop_handle();
    let t = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(50));
        h.stop();
    });
    assert_eq!(g.cpu.run(), Exit::Stopped);
    t.join().unwrap();
    let n = g.cpu.state().gpr[reg::RAX];
    assert!(n > 1000, "the loop ran natively before stopping: {n}");
    // Resumable: the loop continues where it stopped.
    g.cpu.set_budget(Some(10));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().gpr[reg::RAX], n + 5);
    let _ = &g.engine;
}

#[test]
fn budget_spanning_many_chunks() {
    let mut g = guest(0x0770_0000, 64, |a| {
        let mut top = a.create_label();
        a.xor(eax, eax).unwrap();
        a.mov(ecx, 100_000_000).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(rax, 1).unwrap();
        a.dec(ecx).unwrap();
        a.jnz(top).unwrap();
        a.syscall().unwrap();
    });
    let n = 2 + 3 * 10_000_000 + 1; // larger than several internal chunks
    g.cpu.set_budget(Some(n));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 10_000_001);
}
