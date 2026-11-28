//! rdfsbase/wrfsbase/rdgsbase/wrgsbase act on the guest's segment bases (Windows' wow64cpu sets
//! the 32-bit FS base with wrfsbase). Addresses 0x0C40_0000..0x0C60_0000.

use iced_x86::code_asm::*;
use umi::{reg, Engine, Exit, Prot, Vcpu};

#[test]
fn segment_base_instructions_use_the_guest_bases() {
    let base = 0x0C40_0000;
    let data = base + 0x10_0000;
    let e = Engine::new().unwrap();
    e.map(base, 0x1000, Prot::RX).unwrap();
    e.map(data, 0x1_0000, Prot::RW).unwrap();
    e.write(data + 0x10, &0x1122_3344_5566_7788u64.to_le_bytes()).unwrap();
    e.write(data + 0x20, &0x99AA_BBCC_DDEE_FF00u64.to_le_bytes()).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(rax, data).unwrap();
    a.wrfsbase(rax).unwrap();
    a.mov(rbx, qword_ptr(0x10).fs()).unwrap();
    a.rdfsbase(r8).unwrap();
    a.lea(rdx, qword_ptr(rax + 0x20)).unwrap();
    a.wrgsbase(edx).unwrap();
    a.mov(rsi, qword_ptr(0).gs()).unwrap();
    a.rdgsbase(edi).unwrap();
    a.syscall().unwrap();
    e.write(base, &a.assemble(base).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&e).unwrap();
    cpu.state_mut().gpr[reg::RSP] = data + 0xFF00;
    cpu.state_mut().gs_base = 0xDEAD_0000_0000;
    cpu.state_mut().rip = base;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    let s = cpu.state();
    assert_eq!(s.gpr[reg::RBX], 0x1122_3344_5566_7788);
    assert_eq!(s.gpr[reg::R8], data);
    assert_eq!(s.fs_base, data);
    assert_eq!(s.gs_base, data + 0x20, "the 32-bit form zero-extends");
    assert_eq!(s.gpr[reg::RSI], 0x99AA_BBCC_DDEE_FF00);
    assert_eq!(s.gpr[reg::RDI], data + 0x20);
}
