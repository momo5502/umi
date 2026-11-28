use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use umi::{reg, Access, Engine, Exit, Fault, Mode, Prot, TrapInsn, Vcpu};

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    code: u64,
    data: u64,
    stack_top: u64,
}

impl Guest {
    fn new(base: u64, mode: Mode) -> Self {
        let engine = Engine::new().unwrap();
        let data = base + 0x1_0000;
        let stack = base + 0x2_0000;
        engine.map(base, 0x1_0000, Prot::RX).unwrap();
        engine.map(data, 0x1_0000, Prot::RW).unwrap();
        engine.map(stack, 0x1_0000, Prot::RW).unwrap();
        let mut cpu = Vcpu::new(&engine).unwrap();
        cpu.set_mode(mode);
        let stack_top = stack + 0xff00;
        cpu.state_mut().rip = base;
        cpu.state_mut().gpr[reg::RSP] = stack_top;
        Self { engine, cpu, code: base, data, stack_top }
    }

    fn assemble(&self, bits: u32, emit: impl FnOnce(&mut CodeAssembler) -> Vec<CodeLabel>) -> Vec<u64> {
        let mut a = CodeAssembler::new(bits).unwrap();
        let labels = emit(&mut a);
        let result = a.assemble_options(self.code, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        self.engine.write(self.code, &result.inner.code_buffer).unwrap();
        labels.iter().map(|label| result.label_ip(label).unwrap()).collect()
    }

    fn syscall(&mut self) -> u64 {
        match self.cpu.run() {
            Exit::Syscall { pc, next } => {
                assert_eq!(self.cpu.state().rip, next);
                pc
            }
            exit => panic!("expected syscall, got {exit:?}"),
        }
    }
}

#[test]
fn global_hooks_do_not_consume_budget_and_resume_each_instruction_once() {
    let mut g = Guest::new(0x0800_0000, Mode::X64);
    let labels = g.assemble(64, |a| {
        let mut increment = a.create_label();
        let mut syscall = a.create_label();
        a.mov(eax, 1).unwrap();
        a.set_label(&mut increment).unwrap();
        a.inc(eax).unwrap();
        a.set_label(&mut syscall).unwrap();
        a.syscall().unwrap();
        vec![increment, syscall]
    });
    g.cpu.set_global_exec_hook(true);
    g.cpu.set_budget(Some(2));
    assert_eq!(g.cpu.run(), Exit::Hook { pc: g.code });
    assert_eq!(g.cpu.budget_left(), Some(2));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0);
    assert_eq!(g.cpu.run(), Exit::Hook { pc: labels[0] });
    assert_eq!(g.cpu.budget_left(), Some(1));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1);
    // Both exit orders are valid: the hook itself retires no instruction.
    let hooked = match g.cpu.run() {
        Exit::BudgetExhausted => false,
        Exit::Hook { pc } if pc == labels[1] => true,
        exit => panic!("expected exhaustion or a pre-instruction hook, got {exit:?}"),
    };
    assert_eq!(g.cpu.state().rip, labels[1]);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 2);
    assert_eq!(g.cpu.budget_left(), Some(0));
    g.cpu.set_budget(Some(1));
    if !hooked {
        assert_eq!(g.cpu.run(), Exit::Hook { pc: labels[1] });
        assert_eq!(g.cpu.budget_left(), Some(1));
    }
    assert_eq!(g.syscall(), labels[1]);
    assert_eq!(g.cpu.budget_left(), Some(0));
}

#[test]
fn hook_redirect_discards_old_skip_and_removal_executes_pending_instruction() {
    let mut g = Guest::new(0x0810_0000, Mode::X64);
    let labels = g.assemble(64, |a| {
        let mut second = a.create_label();
        a.mov(eax, 1).unwrap();
        a.set_label(&mut second).unwrap();
        a.mov(eax, 2).unwrap();
        a.syscall().unwrap();
        vec![second]
    });
    let first = g.cpu.add_exec_hook(g.code, g.code + 1);
    let second = g.cpu.add_exec_hook(labels[0], labels[0] + 1);
    assert_eq!(g.cpu.run(), Exit::Hook { pc: g.code });
    g.cpu.state_mut().rip = labels[0];
    assert_eq!(g.cpu.run(), Exit::Hook { pc: labels[0] });
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0);
    g.cpu.state_mut().rip = g.code;
    assert_eq!(g.cpu.run(), Exit::Hook { pc: g.code });
    g.cpu.remove_exec_hook(first);
    assert_eq!(g.cpu.run(), Exit::Hook { pc: labels[0] });
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1);
    g.cpu.remove_exec_hook(second);
    g.syscall();
    assert_eq!(g.cpu.state().gpr[reg::RAX], 2);
}

#[test]
fn removing_one_overlapping_hook_keeps_the_other_on_fresh_execution() {
    let mut g = Guest::new(0x0820_0000, Mode::X64);
    g.engine.write(g.code, &[0xff, 0xc0, 0x0f, 0x05]).unwrap(); // inc eax; syscall
    let first = g.cpu.add_exec_hook(g.code, g.code + 1);
    let second = g.cpu.add_exec_hook(g.code, g.code + 2);
    assert_eq!(g.cpu.run(), Exit::Hook { pc: g.code });
    g.cpu.remove_exec_hook(first);
    g.syscall();
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1);
    g.cpu.state_mut().rip = g.code;
    assert_eq!(g.cpu.run(), Exit::Hook { pc: g.code });
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1);
    g.cpu.remove_exec_hook(second);
    g.syscall();
    assert_eq!(g.cpu.state().gpr[reg::RAX], 2);
}

#[test]
fn rdtscp_and_xgetbv_traps_retire_once_without_native_register_effects() {
    let mut g = Guest::new(0x0830_0000, Mode::X64);
    let labels = g.assemble(64, |a| {
        let mut xgetbv = a.create_label();
        let mut syscall = a.create_label();
        a.rdtscp().unwrap();
        a.set_label(&mut xgetbv).unwrap();
        a.xgetbv().unwrap();
        a.set_label(&mut syscall).unwrap();
        a.syscall().unwrap();
        vec![xgetbv, syscall]
    });
    g.cpu.set_trap(TrapInsn::Rdtscp, true);
    g.cpu.set_trap(TrapInsn::Xgetbv, true);
    let state = g.cpu.state_mut();
    state.gpr[reg::RAX] = 0x1122_3344_5566_7788;
    state.gpr[reg::RCX] = 0xdead_beef; // native XGETBV would reject this index
    state.gpr[reg::RDX] = 0x8877_6655_4433_2211;
    state.rflags = 0x202 | 0x890;
    let registers = state.gpr;
    g.cpu.set_budget(Some(1));
    assert_eq!(g.cpu.run(), Exit::Trap { insn: TrapInsn::Rdtscp, pc: g.code, next: labels[0] });
    assert_eq!(g.cpu.state().gpr, registers);
    assert_eq!(g.cpu.budget_left(), Some(0));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    g.cpu.set_budget(Some(1));
    assert_eq!(g.cpu.run(), Exit::Trap { insn: TrapInsn::Xgetbv, pc: labels[0], next: labels[1] });
    assert_eq!(g.cpu.state().gpr, registers);
    assert_eq!(g.cpu.state().rflags & 0x8d5, 0x890);
    assert_eq!(g.cpu.budget_left(), Some(0));
    g.cpu.set_budget(Some(1));
    assert_eq!(g.syscall(), labels[1]);
    assert_eq!(g.cpu.budget_left(), Some(0));
}

#[test]
fn indirect_call_read_fault_refunds_only_unretired_instructions() {
    let mut g = Guest::new(0x0840_0000, Mode::X64);
    let labels = g.assemble(64, |a| {
        let mut call = a.create_label();
        let mut continuation = a.create_label();
        let mut callee = a.create_label();
        a.mov(eax, 7).unwrap();
        a.set_label(&mut call).unwrap();
        a.call(qword_ptr(rdi)).unwrap();
        a.set_label(&mut continuation).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut callee).unwrap();
        a.ret().unwrap();
        vec![call, continuation, callee]
    });
    g.engine.write(g.data, &labels[2].to_le_bytes()).unwrap();
    g.engine.protect(g.data, Prot::NONE).unwrap();
    g.cpu.state_mut().gpr[reg::RDI] = g.data;
    g.cpu.set_budget(Some(3));
    assert_eq!(g.cpu.run(), Exit::Fault { pc: labels[0], fault: Fault::Access { addr: g.data, access: Access::Read } });
    assert_eq!(g.cpu.state().gpr[reg::RAX], 7);
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top);
    assert_eq!(g.cpu.budget_left(), Some(2));
    g.engine.protect(g.data, Prot::RW).unwrap();
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().rip, labels[1]);
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top);
    assert_eq!(g.cpu.budget_left(), Some(0));
    g.cpu.set_budget(Some(1));
    assert_eq!(g.syscall(), labels[1]);
}

#[test]
fn unsupported_retries_do_not_spend_budget_before_explicit_skip() {
    let mut g = Guest::new(0x0850_0000, Mode::X64);
    let labels = g.assemble(64, |a| {
        let mut unsupported = a.create_label();
        let mut after = a.create_label();
        a.mov(eax, 7).unwrap();
        a.set_label(&mut unsupported).unwrap();
        a.mov(ax, ds).unwrap();
        a.set_label(&mut after).unwrap();
        a.mov(eax, 9).unwrap();
        a.syscall().unwrap();
        vec![unsupported, after]
    });
    g.cpu.set_budget(Some(4));
    for _ in 0..2 {
        assert!(matches!(g.cpu.run(), Exit::Unsupported { pc, .. } if pc == labels[0]));
        assert_eq!(g.cpu.state().rip, labels[0]);
        assert_eq!(g.cpu.state().gpr[reg::RAX], 7);
        assert_eq!(g.cpu.budget_left(), Some(3));
    }
    g.cpu.state_mut().rip = labels[1];
    g.syscall();
    assert_eq!(g.cpu.state().gpr[reg::RAX], 9);
    assert_eq!(g.cpu.budget_left(), Some(1));
}

#[test]
fn failed_far_jump_is_refunded_before_repaired_mode_switch() {
    let mut g = Guest::new(0x0860_0000, Mode::X86);
    let labels = g.assemble(32, |a| {
        let mut jump = a.create_label();
        a.mov(eax, 7).unwrap();
        a.set_label(&mut jump).unwrap();
        a.jmp(fword_ptr(ebx)).unwrap();
        vec![jump]
    });
    let target = g.code + 0x8000;
    g.engine.write(target, &[0x0f, 0x05]).unwrap();
    g.engine.write(g.data, &(target as u32).to_le_bytes()).unwrap();
    g.engine.write(g.data + 4, &0x13_u16.to_le_bytes()).unwrap();
    g.cpu.state_mut().gpr[reg::RBX] = g.data;
    g.cpu.set_budget(Some(3));
    assert_eq!(g.cpu.run(), Exit::Fault { pc: labels[0], fault: Fault::GeneralProtection });
    assert_eq!(g.cpu.mode(), Mode::X86);
    assert_eq!(g.cpu.budget_left(), Some(2));
    g.engine.write(g.data + 4, &0x33_u16.to_le_bytes()).unwrap();
    assert_eq!(g.syscall(), target);
    assert_eq!(g.cpu.mode(), Mode::X64);
    assert_eq!(g.cpu.state().gpr[reg::RAX] as u32, 7);
    assert_eq!(g.cpu.budget_left(), Some(0));
}

#[test]
fn async_stop_after_guest_handshake_resumes_with_exact_budget() {
    let mut g = Guest::new(0x0870_0000, Mode::X64);
    let address = g.data;
    let labels = g.assemble(64, |a| {
        let mut top = a.create_label();
        let mut jump = a.create_label();
        a.mov(eax, 1).unwrap();
        a.xchg(qword_ptr(address), rax).unwrap(); // atomic publication to the host worker
        a.set_label(&mut top).unwrap();
        a.inc(r8).unwrap();
        a.set_label(&mut jump).unwrap();
        a.jmp(top).unwrap();
        vec![top, jump]
    });
    g.cpu.set_stoppable(true);
    let handle = g.cpu.stop_handle();
    let abort = Arc::new(AtomicBool::new(false));
    let worker_abort = abort.clone();
    let engine = g.engine.clone();
    let worker = std::thread::spawn(move || {
        let _engine = engine;
        // Guest XCHG is an atomic publication; the mapping stays alive through the worker join.
        let marker = unsafe { &*(address as *const AtomicU64) };
        while marker.load(Ordering::Acquire) == 0 {
            if worker_abort.load(Ordering::Acquire) { return false; }
            std::thread::yield_now();
        }
        handle.stop();
        true
    });
    let exit = g.cpu.run();
    abort.store(true, Ordering::Release);
    let requested = worker.join().unwrap();
    assert_eq!(exit, Exit::Stopped);
    assert!(requested);
    assert_eq!(g.cpu.state().rip, labels[0]);
    let count = g.cpu.state().gpr[reg::R8];
    g.cpu.set_budget(Some(1));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().gpr[reg::R8], count + 1);
    assert_eq!(g.cpu.state().rip, labels[1]);
    assert_eq!(g.cpu.budget_left(), Some(0));
}
