use umi::{reg, Engine, Exit, Prot, Vcpu};

#[test]
fn instruction_fetch_crosses_adjacent_executable_mappings() {
    let base = 0x0ed0_0000;
    let boundary = base + 0x1000;
    let stack = base + 0x2_0000;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RX).unwrap();
    engine.map(boundary, 0x1000, Prot::RX).unwrap();
    engine.map(stack, 0x10000, Prot::RW).unwrap();
    // mov eax, 42 straddles the independently mapped pages; syscall begins in the second page.
    engine.write(boundary - 1, &[0xb8]).unwrap();
    engine.write(boundary, &[42, 0, 0, 0, 0x0f, 0x05]).unwrap();

    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = boundary - 1;
    cpu.state_mut().gpr[reg::RSP] = stack + 0xff00;
    assert!(matches!(cpu.run(), Exit::Syscall { next, .. } if next == boundary + 6));
    assert_eq!(cpu.state().gpr[reg::RAX], 42);
}


#[test]
fn emulated_far_call_stack_access_crosses_adjacent_writable_mappings() {
    let base = 0x0ed8_0000_u64;
    let target = base + 0x100;
    let stack = base + 0x2_0000;
    let boundary = stack + 0x1000;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RX).unwrap();
    engine.map(stack, 0x1000, Prot::RW).unwrap();
    engine.map(boundary, 0x1000, Prot::RW).unwrap();
    let mut call = vec![0x9a];
    call.extend_from_slice(&(target as u32).to_le_bytes());
    call.extend_from_slice(&0x23_u16.to_le_bytes());
    engine.write(base, &call).unwrap();
    engine.write(target, &[0x0f, 0x34]).unwrap(); // sysenter

    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.set_mode(umi::Mode::X86);
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = boundary + 2;
    let exit = cpu.run();
    assert!(matches!(exit, Exit::Syscall { pc, .. } if pc == target), "{exit:?}");
    assert_eq!(cpu.state().gpr[reg::RSP], boundary - 6);
}

#[test]
fn emulated_far_return_stack_access_crosses_adjacent_writable_mappings() {
    let base = 0x0edc_0000_u64;
    let target = base + 0x100;
    let stack = base + 0x2_0000;
    let boundary = stack + 0x1000;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RX).unwrap();
    engine.map(stack, 0x1000, Prot::RW).unwrap();
    engine.map(boundary, 0x1000, Prot::RW).unwrap();
    engine.write(base, &[0xcb]).unwrap(); // retf
    engine.write(target, &[0x0f, 0x34]).unwrap(); // sysenter
    let ip = (target as u32).to_le_bytes();
    engine.write(boundary - 2, &ip[..2]).unwrap();
    engine.write(boundary, &ip[2..]).unwrap();
    engine.write(boundary + 2, &0x23_u32.to_le_bytes()).unwrap();

    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.set_mode(umi::Mode::X86);
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = boundary - 2;
    let exit = cpu.run();
    assert!(matches!(exit, Exit::Syscall { pc, .. } if pc == target), "{exit:?}");
    assert_eq!(cpu.state().gpr[reg::RSP], boundary + 6);
}

#[test]
fn public_memory_access_spans_mappings_but_not_gaps() {
    let base = 0x0ee0_0000;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RW).unwrap();
    engine.map(base + 0x1000, 0x1000, Prot::R).unwrap();
    let bytes = [1, 2, 3, 4];
    engine.write(base + 0xffe, &bytes).unwrap();
    let mut out = [0; 4];
    engine.read(base + 0xffe, &mut out).unwrap();
    assert_eq!(out, bytes);
    assert!(matches!(engine.write(base + 0x1fff, &[5, 6]), Err(umi::Error::NotMapped)));
    assert!(matches!(engine.read(base + 0x1fff, &mut out[..2]), Err(umi::Error::NotMapped)));
    assert_eq!(out, bytes);
    let mut last = [0];
    engine.read(base + 0x1fff, &mut last).unwrap();
    assert_eq!(last, [0]);
}
