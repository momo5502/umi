use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::Arc;
use umi::{reg, Access, Engine, Exit, Fault, Mode, Prot, Vcpu};

const REGION: u64 = 0x1_0000;
const ARITHMETIC_FLAGS: u64 = 0x8d5;

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    code: u64,
    data: u64,
    stack: u64,
    stack_top: u64,
}

impl Guest {
    fn new(base: u64) -> Self {
        let engine = Engine::new().unwrap();
        let data = base + REGION;
        let stack = base + 2 * REGION;
        engine.map(base, REGION, Prot::RX).unwrap();
        engine.map(data, REGION, Prot::RW).unwrap();
        engine.map(stack, REGION, Prot::RW).unwrap();
        let mut cpu = Vcpu::new(&engine).unwrap();
        cpu.set_mode(Mode::X86);
        let stack_top = stack + REGION - 0x100;
        cpu.state_mut().rip = base;
        cpu.state_mut().gpr[reg::RSP] = stack_top;
        Self { engine, cpu, code: base, data, stack, stack_top }
    }

    fn assemble(&self, bits: u32, offset: u64, emit: impl FnOnce(&mut CodeAssembler) -> Vec<CodeLabel>) -> Vec<u64> {
        let mut a = CodeAssembler::new(bits).unwrap();
        let labels = emit(&mut a);
        let pc = self.code + offset;
        let result = a.assemble_options(pc, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        self.engine.write(pc, &result.inner.code_buffer).unwrap();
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

fn far_pointer(offset: u32, selector: u16) -> [u8; 6] {
    let mut bytes = [0; 6];
    bytes[..4].copy_from_slice(&offset.to_le_bytes());
    bytes[4..].copy_from_slice(&selector.to_le_bytes());
    bytes
}

fn iret_frame32(ip: u32, selector: u32, flags: u32) -> [u8; 12] {
    let mut bytes = [0; 12];
    bytes[..4].copy_from_slice(&ip.to_le_bytes());
    bytes[4..8].copy_from_slice(&selector.to_le_bytes());
    bytes[8..].copy_from_slice(&flags.to_le_bytes());
    bytes
}

#[test]
fn x86_ibl_preserves_overflow_sign_auxiliary_carry_and_parity_flags() {
    let mut g = Guest::new(0x0300_0000);
    g.assemble(32, 0, |a| {
        let mut callee = a.create_label();
        let mut destination = a.create_label();
        a.call(callee).unwrap();
        a.jmp(edx).unwrap();
        a.set_label(&mut callee).unwrap();
        a.ret().unwrap();
        a.set_label(&mut destination).unwrap();
        a.sysenter().unwrap();
        vec![destination]
    }).into_iter().for_each(|pc| g.cpu.state_mut().gpr[reg::RDX] = pc);
    for flags in [0x890, 0x45] {
        g.cpu.state_mut().rip = g.code;
        g.cpu.state_mut().rflags = 0x202 | flags;
        g.cpu.state_mut().gpr[reg::RAX] = 0x1234_5678;
        g.syscall();
        assert_eq!(g.cpu.mode(), Mode::X86);
        assert_eq!(g.cpu.state().rflags & ARITHMETIC_FLAGS, flags);
        assert_eq!(g.cpu.state().gpr[reg::RAX] as u32, 0x1234_5678);
        assert_eq!(g.cpu.state().gpr[reg::RSP] as u32, g.stack_top as u32);
    }
}

#[test]
fn x86_call_esp_operand_precedes_four_byte_push_and_ret_imm() {
    let mut g = Guest::new(0x0310_0000);
    let labels = g.assemble(32, 0, |a| {
        let mut continuation = a.create_label();
        let mut callee = a.create_label();
        a.call(dword_ptr(esp)).unwrap();
        a.set_label(&mut continuation).unwrap();
        a.sysenter().unwrap();
        a.set_label(&mut callee).unwrap();
        a.mov(eax, dword_ptr(esp)).unwrap();
        a.ret_1(0x10).unwrap();
        vec![continuation, callee]
    });
    g.engine.write(g.stack_top, &(labels[1] as u32).to_le_bytes()).unwrap();
    assert_eq!(g.syscall(), labels[0]);
    assert_eq!(g.cpu.state().gpr[reg::RAX] as u32, labels[0] as u32);
    assert_eq!(g.cpu.state().gpr[reg::RSP] as u32, (g.stack_top + 0x10) as u32);
}

#[test]
fn x86_far_pointer_effective_address_wraps_at_32_bits() {
    let mut g = Guest::new(0x0320_0000);
    g.assemble(32, 0, |a| {
        a.jmp(fword_ptr(ebx + esi)).unwrap();
        vec![]
    });
    g.engine.write(g.code + 0x8000, &[0x0f, 0x05]).unwrap();
    g.engine.write(g.data, &far_pointer((g.code + 0x8000) as u32, 0x33)).unwrap();
    g.cpu.state_mut().gpr[reg::RBX] = 0xffff_fff0;
    g.cpu.state_mut().gpr[reg::RSI] = g.data + 0x10;
    assert_eq!(g.syscall(), g.code + 0x8000);
    assert_eq!(g.cpu.mode(), Mode::X64);
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top);
}

#[test]
fn far_call_stack_uses_configured_virtual_code_selectors() {
    let mut g = Guest::new(0x0330_0000);
    g.cpu.set_code_selectors(0x1b, 0x2b);
    let labels = g.assemble(32, 0, |a| {
        let mut continuation = a.create_label();
        a.call(fword_ptr(ebx)).unwrap();
        a.set_label(&mut continuation).unwrap();
        a.sysenter().unwrap();
        vec![continuation]
    });
    g.assemble(64, 0x8000, |a| {
        a.mov(eax, dword_ptr(rsp)).unwrap();
        a.mov(edx, dword_ptr(rsp + 4)).unwrap();
        a.db(&[0xcb]).unwrap(); // operand-size-32 RETF in 64-bit mode
        vec![]
    });
    g.engine.write(g.data, &far_pointer((g.code + 0x8000) as u32, 0x2b)).unwrap();
    g.cpu.state_mut().gpr[reg::RBX] = g.data;
    assert_eq!(g.syscall(), labels[0]);
    assert_eq!(g.cpu.mode(), Mode::X86);
    assert_eq!(g.cpu.state().gpr[reg::RAX] as u32, labels[0] as u32);
    assert_eq!(g.cpu.state().gpr[reg::RDX] as u32, 0x1b);
    assert_eq!(g.cpu.state().gpr[reg::RSP] as u32, g.stack_top as u32);
}

#[test]
fn retfq_selector_read_fault_keeps_mode_and_rsp_until_repaired() {
    let mut g = Guest::new(0x0340_0000);
    g.engine.write(g.code, &[0x0f, 0x34]).unwrap();
    let return_pc = g.code + 0x8000;
    g.engine.write(return_pc, &[0x48, 0xcb]).unwrap();
    let upper = g.stack + REGION;
    g.engine.map(upper, REGION, Prot::NONE).unwrap();
    let stack_ptr = upper - 8;
    g.engine.write(stack_ptr, &g.code.to_le_bytes()).unwrap();
    g.engine.write(upper, &0x23_u16.to_le_bytes()).unwrap();
    g.cpu.set_mode(Mode::X64);
    g.cpu.state_mut().rip = return_pc;
    g.cpu.state_mut().gpr[reg::RSP] = stack_ptr;
    g.cpu.state_mut().rflags = 0x202 | 0x890;
    assert_eq!(g.cpu.run(), Exit::Fault { pc: return_pc, fault: Fault::Access { addr: upper, access: Access::Read } });
    assert_eq!(g.cpu.mode(), Mode::X64);
    assert_eq!(g.cpu.state().rip, return_pc);
    assert_eq!(g.cpu.state().gpr[reg::RSP], stack_ptr);
    assert_eq!(g.cpu.state().rflags & ARITHMETIC_FLAGS, 0x890);
    g.engine.protect(upper, Prot::RW).unwrap();
    assert_eq!(g.syscall(), g.code);
    assert_eq!(g.cpu.mode(), Mode::X86);
    assert_eq!(g.cpu.state().gpr[reg::RSP] as u32, (stack_ptr + 16) as u32);
}

#[test]
fn iretd_bad_selector_does_not_partially_restore_flags_or_stack() {
    let mut g = Guest::new(0x0350_0000);
    g.engine.write(g.code, &[0xcf]).unwrap();
    let target = g.code + 0x100;
    g.engine.write(target, &[0x0f, 0x34]).unwrap();
    g.engine.write(g.stack_top, &iret_frame32(target as u32, 0x13, 0x202 | 0x45)).unwrap();
    g.cpu.state_mut().rflags = 0x202 | 0x890;
    assert_eq!(g.cpu.run(), Exit::Fault { pc: g.code, fault: Fault::GeneralProtection });
    assert_eq!(g.cpu.mode(), Mode::X86);
    assert_eq!(g.cpu.state().rip, g.code);
    assert_eq!(g.cpu.state().gpr[reg::RSP] as u32, g.stack_top as u32);
    assert_eq!(g.cpu.state().rflags & ARITHMETIC_FLAGS, 0x890);
    g.engine.write(g.stack_top + 4, &0x23_u32.to_le_bytes()).unwrap();
    assert_eq!(g.syscall(), target);
    assert_eq!(g.cpu.state().rflags & ARITHMETIC_FLAGS, 0x45);
    assert_eq!(g.cpu.state().gpr[reg::RSP] as u32, (g.stack_top + 12) as u32);
}

#[test]
fn user_iretd_cannot_clear_if_when_iopl_is_zero() {
    let mut g = Guest::new(0x0360_0000);
    g.engine.write(g.code, &[0xcf]).unwrap();
    g.engine.write(g.stack_top, &iret_frame32(g.data as u32, 0x23, 0x3)).unwrap();
    g.cpu.state_mut().rflags = 0x202;
    assert_eq!(g.cpu.run(), Exit::Fault { pc: g.data, fault: Fault::Access { addr: g.data, access: Access::Execute } });
    assert_eq!(g.cpu.mode(), Mode::X86);
    assert_eq!(g.cpu.state().gpr[reg::RSP] as u32, (g.stack_top + 12) as u32);
    assert_eq!(g.cpu.state().rflags & 0x200, 0x200, "CPL 3 exceeds IOPL 0, so IRETD must preserve IF");
    assert_eq!(g.cpu.state().rflags & 1, 1);
}
