use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use umi::{reg, Engine, Exit, Mode, Prot, Vcpu};

#[test]
fn x86_operand_size_16_fnstenv_saves_guest_ip_without_writing_past_14_bytes() {
    let base = 0x0e10_0000;
    let area = base + 0x1_0000;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1_0000, Prot::RX).unwrap();
    engine.map(area, 0x1_0000, Prot::RW).unwrap();
    engine.write(area, &[0xa5; 16]).unwrap();
    let mut a = CodeAssembler::new(32).unwrap();
    let mut fld = a.create_label();
    a.mov(ebx, area as u32).unwrap();
    a.nop().unwrap();
    a.set_label(&mut fld).unwrap();
    a.fld1().unwrap();
    // Operand-size override: FNSTENV [EBX] stores the 14-byte environment, FIP16 at +6.
    a.db(&[0x66, 0xd9, 0x33]).unwrap();
    a.fstp(st0).unwrap();
    a.sysenter().unwrap();
    let result = a.assemble_options(base, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(base, &result.inner.code_buffer).unwrap();
    let expected = result.label_ip(&fld).unwrap() as u16;
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.set_mode(Mode::X86);
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = area + 0xff00;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    let mut env = [0; 16];
    engine.read(area, &mut env).unwrap();
    assert_eq!(u16::from_le_bytes([env[6], env[7]]), expected);
    assert_eq!(&env[14..], &[0xa5; 2], "14-byte save must not overwrite adjacent data");
}
