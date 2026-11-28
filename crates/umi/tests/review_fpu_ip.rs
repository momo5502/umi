use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use umi::{reg, Engine, Exit, Prot, Vcpu};

#[test]
fn last_x87_instruction_pointer_survives_translation_cache_flush() {
    let base = 0x0e00_0000;
    let area = base + 0x1_0000;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1_0000, Prot::RX).unwrap();
    engine.map(area, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    let mut fld = a.create_label();
    a.nop().unwrap();
    a.set_label(&mut fld).unwrap();
    a.fld1().unwrap();
    a.syscall().unwrap();
    a.mov(rbx, area).unwrap();
    a.fxsave64(ptr(rbx)).unwrap();
    a.fstp(st0).unwrap();
    a.syscall().unwrap();
    let result = a.assemble_options(base, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(base, &result.inner.code_buffer).unwrap();
    let expected = result.label_ip(&fld).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = area + 0xff00;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    cpu.flush();
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    let mut fip = [0; 8];
    engine.read(area + 8, &mut fip).unwrap();
    assert_eq!(u64::from_le_bytes(fip), expected);
}
