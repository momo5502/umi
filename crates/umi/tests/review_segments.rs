use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::Arc;
use umi::{reg, Access, Engine, Exit, Fault, Mode, Prot, Vcpu};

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

    fn qword(&self, address: u64) -> u64 {
        let mut bytes = [0; 8];
        self.engine.read(address, &mut bytes).unwrap();
        u64::from_le_bytes(bytes)
    }
}

#[test]
fn segment_pop_rsp_destination_uses_post_increment_stack_pointer() {
    let mut g = Guest::new(0x0500_0000, Mode::X64);
    g.assemble(64, |a| {
        a.pop(qword_ptr(rsp).gs()).unwrap();
        a.syscall().unwrap();
        vec![]
    });
    let value = 0x1234_5678_9abc_def0_u64;
    g.engine.write(g.stack_top, &value.to_le_bytes()).unwrap();
    g.engine.write(g.stack_top + 8, &0x8877_6655_4433_2211_u64.to_le_bytes()).unwrap();
    g.cpu.state_mut().gs_base = 0;
    g.cpu.state_mut().gpr[reg::RAX] = 0xcafe_babe_dead_beef;
    g.cpu.state_mut().rflags = 0x202 | 0x890;
    g.syscall();
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top + 8);
    assert_eq!(g.qword(g.stack_top + 8), value, "POP computes an RSP-based destination after incrementing RSP");
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0xcafe_babe_dead_beef);
    assert_eq!(g.cpu.state().rflags & 0x8d5, 0x890);
}

#[test]
fn segment_cmpxchg16b_preserves_all_implicit_operands_and_scratch() {
    let mut g = Guest::new(0x0510_0000, Mode::X64);
    g.assemble(64, |a| {
        a.cmpxchg16b(xmmword_ptr(rsi + rdi * 2).gs()).unwrap();
        a.syscall().unwrap();
        vec![]
    });
    let old = [0x1111_2222_3333_4444_u64, 0x5555_6666_7777_8888];
    let new = [0x9999_aaaa_bbbb_cccc_u64, 0xdddd_eeee_ffff_0000];
    g.engine.write(g.data + 0x40, &old[0].to_le_bytes()).unwrap();
    g.engine.write(g.data + 0x48, &old[1].to_le_bytes()).unwrap();
    let state = g.cpu.state_mut();
    state.gs_base = g.data;
    state.gpr[reg::RAX] = old[0];
    state.gpr[reg::RDX] = old[1];
    state.gpr[reg::RBX] = new[0];
    state.gpr[reg::RCX] = new[1];
    state.gpr[reg::RSI] = 0x20;
    state.gpr[reg::RDI] = 0x10;
    state.gpr[reg::RBP] = 0xabad_1dea_cafe_babe;
    g.syscall();
    assert_eq!([g.qword(g.data + 0x40), g.qword(g.data + 0x48)], new);
    assert_eq!(g.cpu.state().gpr[reg::RAX], old[0]);
    assert_eq!(g.cpu.state().gpr[reg::RDX], old[1]);
    assert_eq!(g.cpu.state().gpr[reg::RBP], 0xabad_1dea_cafe_babe);
    assert_ne!(g.cpu.state().rflags & 0x40, 0);
}

#[test]
fn segment_high_byte_load_preserves_other_rax_bits_and_scratch() {
    let mut g = Guest::new(0x0520_0000, Mode::X64);
    g.assemble(64, |a| {
        a.mov(ah, byte_ptr(rdi + rcx * 2 - 0x10).gs()).unwrap();
        a.syscall().unwrap();
        vec![]
    });
    g.engine.write(g.data + 0x28, &[0x7e]).unwrap();
    let state = g.cpu.state_mut();
    state.gs_base = g.data;
    state.gpr[reg::RAX] = 0x1234_5678_9abc_def0;
    state.gpr[reg::RCX] = 4;
    state.gpr[reg::RDI] = 0x30;
    state.gpr[reg::RDX] = 0x8877_6655_4433_2211;
    state.rflags = 0x202 | 0x45;
    g.syscall();
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0x1234_5678_9abc_7ef0);
    assert_eq!(g.cpu.state().gpr[reg::RDX], 0x8877_6655_4433_2211);
    assert_eq!(g.cpu.state().rflags & 0x8d5, 0x45);
}

#[test]
fn cached_x86_fs_access_observes_changed_guest_base_without_retranslation() {
    let mut g = Guest::new(0x0530_0000, Mode::X86);
    g.assemble(32, |a| {
        a.mov(eax, dword_ptr(0x18_u32).fs()).unwrap();
        a.sysenter().unwrap();
        vec![]
    });
    g.engine.write(g.data + 0x18, &0x1122_3344_u32.to_le_bytes()).unwrap();
    g.engine.write(g.data + 0x1018, &0xaabb_ccdd_u32.to_le_bytes()).unwrap();
    for (base, value) in [(g.data, 0x1122_3344), (g.data + 0x1000, 0xaabb_ccdd)] {
        g.cpu.state_mut().rip = g.code;
        g.cpu.state_mut().fs_base = base;
        g.cpu.state_mut().gpr[reg::RCX] = 0x5566_7788;
        g.syscall();
        assert_eq!(g.cpu.state().gpr[reg::RAX] as u32, value);
        assert_eq!(g.cpu.state().gpr[reg::RCX] as u32, 0x5566_7788);
        assert_eq!(g.cpu.state().gpr[reg::RSP] as u32, g.stack_top as u32);
    }
}

#[test]
fn segment_indirect_call_fault_restores_nested_scratch_and_retries() {
    let mut g = Guest::new(0x0540_0000, Mode::X64);
    let labels = g.assemble(64, |a| {
        let mut continuation = a.create_label();
        let mut callee = a.create_label();
        a.call(qword_ptr(rdi + 0x20).gs()).unwrap();
        a.set_label(&mut continuation).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut callee).unwrap();
        a.ret().unwrap();
        vec![continuation, callee]
    });
    g.engine.write(g.data + 0x120, &labels[1].to_le_bytes()).unwrap();
    g.engine.protect(g.data, Prot::NONE).unwrap();
    let state = g.cpu.state_mut();
    state.gs_base = g.data;
    state.gpr[reg::RAX] = 0x1111_2222_3333_4444;
    state.gpr[reg::RDX] = 0x5555_6666_7777_8888;
    state.gpr[reg::RCX] = 0x9999_aaaa_bbbb_cccc;
    state.gpr[reg::RDI] = 0x100;
    state.rflags = 0x202 | 0x890;
    let before = *state;
    assert_eq!(g.cpu.run(), Exit::Fault { pc: g.code, fault: Fault::Access { addr: g.data + 0x120, access: Access::Read } });
    assert_eq!(g.cpu.state().gpr, before.gpr);
    assert_eq!(g.cpu.state().rflags & 0x8d5, 0x890);
    g.engine.protect(g.data, Prot::R).unwrap();
    assert_eq!(g.syscall(), labels[0]);
    assert_eq!(g.cpu.state().gpr[reg::RAX], before.gpr[reg::RAX]);
    assert_eq!(g.cpu.state().gpr[reg::RDX], before.gpr[reg::RDX]);
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top);
}
