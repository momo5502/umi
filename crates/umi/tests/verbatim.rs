use umi::{reg, Access, Engine, Exit, Fault, Mode, Prot, Vcpu};

#[test]
fn maximum_length_instruction_preserves_fault_pc_partial_registers_and_budget() {
    for mode in [Mode::X86, Mode::X64] {
        let base = 0x3300_0000;
        let data = base + 0x1_0000;
        let stack = base + 0x2_0000;
        let engine = Engine::new().unwrap();
        engine.map(base, 0x1000, Prot::RX).unwrap();
        engine.map(stack, 0x1_0000, Prot::RW).unwrap();
        let mut code = vec![0xB8, 0x44, 0x33, 0x22, 0x11];
        code.extend_from_slice(&[0x66; 13]);
        code.extend_from_slice(&[0x8B, 0x06]);
        code.extend_from_slice(&[0x66, 0x83, 0xC0, 0x01]);
        code.extend_from_slice(if mode == Mode::X64 { &[0x0F, 0x05] } else { &[0x0F, 0x34] });
        engine.write(base, &code).unwrap();
        let mut cpu = Vcpu::new(&engine).unwrap();
        cpu.set_mode(mode);
        cpu.set_budget(Some(100));
        cpu.state_mut().rip = base;
        cpu.state_mut().gpr[reg::RSI] = data;
        cpu.state_mut().gpr[reg::RSP] = stack + 0xFF00;
        assert_eq!(cpu.run(), Exit::Fault { pc: base + 5, fault: Fault::Access { addr: data, access: Access::Read } });
        assert_eq!(cpu.state().rip, base + 5);
        assert_eq!(cpu.state().gpr[reg::RAX], 0x1122_3344);
        assert_eq!(cpu.budget_left(), Some(99));
        engine.map(data, 0x1000, Prot::RW).unwrap();
        engine.write(data, &0x5566u16.to_le_bytes()).unwrap();
        cpu.set_budget(Some(2));
        assert_eq!(cpu.run(), Exit::BudgetExhausted);
        assert_eq!(cpu.state().rip, base + 24);
        assert_eq!(cpu.state().gpr[reg::RAX], 0x1122_5567);
        cpu.set_budget(Some(1));
        assert_eq!(cpu.run(), Exit::Syscall { pc: base + 24, next: base + 26 });
        assert_eq!(cpu.budget_left(), Some(0));
    }
}
