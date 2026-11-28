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

#[repr(C, align(16))]
struct FxArea([u8; 512]);

fn native_fxsave64_fip(sentinel: u64) -> u64 {
    let mut area = FxArea([0; 512]);
    area.0[8..16].copy_from_slice(&sentinel.to_le_bytes());
    unsafe {
        core::arch::asm!(
            "fld1",
            "fxsave64 [{area}]",
            "fstp st(0)",
            area = in(reg) area.0.as_mut_ptr(),
            options(nostack),
        );
    }
    u64::from_le_bytes(area.0[8..16].try_into().unwrap())
}

#[test]
fn fxsave64_preserves_the_native_absent_fip_result() {
    let base = 0x0e18_0000;
    let area = base + 0x1_0000;
    let sentinel = 0x0123_4567_89ab_cdef;
    let native_fip = native_fxsave64_fip(sentinel);
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1_0000, Prot::RX).unwrap();
    engine.map(area, 0x1_0000, Prot::RW).unwrap();
    engine.write(area + 8, &sentinel.to_le_bytes()).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    let mut fld = a.create_label();
    a.set_label(&mut fld).unwrap();
    a.fld1().unwrap();
    a.mov(rbx, area).unwrap();
    a.fxsave64(ptr(rbx)).unwrap();
    a.fstp(st0).unwrap();
    a.syscall().unwrap();
    let result = a.assemble_options(base, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(base, &result.inner.code_buffer).unwrap();
    let guest_fip = result.label_ip(&fld).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = area + 0xff00;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    let mut actual = [0; 8];
    engine.read(area + 8, &mut actual).unwrap();
    let expected = if native_fip == 0 || native_fip == sentinel { native_fip } else { guest_fip };
    assert_eq!(u64::from_le_bytes(actual), expected);
}

#[test]
fn selective_block_invalidation_remaps_the_saved_x87_fip() {
    let base = 0x0e1a_0000;
    let save = base + 0x1000;
    let area = base + 0x1_0000;
    let stack = base + 0x2_0000;
    let sentinel = 0x0123_4567_89ab_cdef;
    let native_fip = native_fxsave64_fip(sentinel);
    let engine = Engine::new().unwrap();
    engine.map(base, 0x2000, Prot::RX).unwrap();
    engine.map(area, 0x1000, Prot::RW).unwrap();
    engine.map(stack, 0x1000, Prot::RW).unwrap();
    engine.write(area + 8, &sentinel.to_le_bytes()).unwrap();

    let mut first = CodeAssembler::new(64).unwrap();
    let mut fld = first.create_label();
    first.set_label(&mut fld).unwrap();
    first.fld1().unwrap();
    first.syscall().unwrap();
    let result = first.assemble_options(base, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    let guest_fip = result.label_ip(&fld).unwrap();
    engine.write(base, &result.inner.code_buffer).unwrap();
    let mut second = CodeAssembler::new(64).unwrap();
    second.mov(rbx, area).unwrap();
    second.fxsave64(ptr(rbx)).unwrap();
    second.fstp(st0).unwrap();
    second.syscall().unwrap();
    engine.write(save, &second.assemble(save).unwrap()).unwrap();

    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = stack + 0x0f00;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    engine.write(base, &[0x90]).unwrap(); // queue only the block holding FLD1
    cpu.state_mut().rip = save;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));

    let mut actual = [0; 8];
    engine.read(area + 8, &mut actual).unwrap();
    let expected = if native_fip == 0 || native_fip == sentinel { native_fip } else { guest_fip };
    assert_eq!(u64::from_le_bytes(actual), expected);
}
