use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::Arc;
use umi::{reg, Access, Engine, Exit, Fault, Prot, Vcpu};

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
        let stack_top = stack + REGION - 0x100;
        cpu.state_mut().rip = base;
        cpu.state_mut().gpr[reg::RSP] = stack_top;
        Self { engine, cpu, code: base, data, stack, stack_top }
    }

    fn assemble(&mut self, emit: impl FnOnce(&mut CodeAssembler) -> Vec<CodeLabel>) -> Vec<u64> {
        let mut a = CodeAssembler::new(64).unwrap();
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

    fn access_fault(&mut self, pc: u64, addr: u64, access: Access) {
        assert_eq!(self.cpu.run(), Exit::Fault { pc, fault: Fault::Access { addr, access } });
        assert_eq!(self.cpu.state().rip, pc);
    }
}

fn rip_load_and_syscall(pc: u64, target: u64) -> Vec<u8> {
    let displacement = i32::try_from(i128::from(target) - i128::from(pc + 7)).unwrap();
    let mut bytes = vec![0x4c, 0x8b, 0x15]; // mov r10, [rip + disp32]
    bytes.extend_from_slice(&displacement.to_le_bytes());
    bytes.extend_from_slice(&[0x0f, 0x05]);
    bytes
}

#[test]
fn arithmetic_flags_survive_cold_and_warm_call_return_and_indirect_dispatch() {
    let mut g = Guest::new(0x0400_0000);
    g.assemble(|a| {
        let mut callee = a.create_label();
        let mut destination = a.create_label();
        a.call(callee).unwrap();
        a.lea(rdx, qword_ptr(destination)).unwrap();
        a.jmp(rdx).unwrap();
        a.set_label(&mut callee).unwrap();
        a.ret().unwrap();
        a.set_label(&mut destination).unwrap();
        a.syscall().unwrap();
        vec![]
    });
    for flags in [0x890, 0x45] {
        g.cpu.state_mut().rip = g.code;
        g.cpu.state_mut().rflags = 0x202 | flags;
        g.cpu.state_mut().gpr[reg::RAX] = 0x1234_5678_9abc_def0;
        g.cpu.state_mut().gpr[reg::R8] = 0x9876_5432_10fe_dcba;
        g.syscall();
        let state = g.cpu.state();
        assert_eq!(state.rflags & ARITHMETIC_FLAGS, flags);
        assert_eq!(state.gpr[reg::R11] & ARITHMETIC_FLAGS, flags);
        assert_eq!(state.gpr[reg::RAX], 0x1234_5678_9abc_def0);
        assert_eq!(state.gpr[reg::R8], 0x9876_5432_10fe_dcba);
        assert_eq!(state.gpr[reg::RSP], g.stack_top);
    }
}

#[test]
fn indirect_call_reads_rsp_relative_target_before_pushing_return_address() {
    let mut g = Guest::new(0x0410_0000);
    let labels = g.assemble(|a| {
        let mut continuation = a.create_label();
        let mut callee = a.create_label();
        a.call(qword_ptr(rsp)).unwrap();
        a.set_label(&mut continuation).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut callee).unwrap();
        a.mov(rax, qword_ptr(rsp)).unwrap();
        a.ret().unwrap();
        vec![continuation, callee]
    });
    g.engine.write(g.stack_top, &labels[1].to_le_bytes()).unwrap();
    assert_eq!(g.syscall(), labels[0]);
    assert_eq!(g.cpu.state().gpr[reg::RAX], labels[0]);
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top);
}

#[test]
fn indirect_call_target_read_fault_preserves_state_and_retries() {
    let mut g = Guest::new(0x0420_0000);
    let labels = g.assemble(|a| {
        let mut continuation = a.create_label();
        let mut callee = a.create_label();
        a.call(qword_ptr(rdx + rcx * 8)).unwrap();
        a.set_label(&mut continuation).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut callee).unwrap();
        a.add(r8, 1).unwrap();
        a.ret().unwrap();
        vec![continuation, callee]
    });
    let pointer = g.data + 24;
    g.engine.write(pointer, &labels[1].to_le_bytes()).unwrap();
    g.engine.protect(g.data, Prot::NONE).unwrap();
    g.cpu.state_mut().gpr[reg::RAX] = 0x1020_3040_5060_7080;
    g.cpu.state_mut().gpr[reg::RCX] = 3;
    g.cpu.state_mut().gpr[reg::RDX] = g.data;
    g.cpu.state_mut().gpr[reg::R8] = 17;
    g.cpu.state_mut().rflags = 0x202 | 0x890;
    g.access_fault(g.code, pointer, Access::Read);
    let state = g.cpu.state();
    assert_eq!(state.gpr[reg::RAX], 0x1020_3040_5060_7080);
    assert_eq!(state.gpr[reg::RCX], 3);
    assert_eq!(state.gpr[reg::RDX], g.data);
    assert_eq!(state.gpr[reg::RSP], g.stack_top);
    assert_eq!(state.gpr[reg::R8], 17);
    assert_eq!(state.rflags & ARITHMETIC_FLAGS, 0x890);
    g.engine.protect(g.data, Prot::R).unwrap();
    assert_eq!(g.syscall(), labels[0]);
    assert_eq!(g.cpu.state().gpr[reg::R8], 18);
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top);
}

#[test]
fn ret_imm_stack_read_fault_does_not_apply_either_stack_adjustment() {
    let mut g = Guest::new(0x0430_0000);
    g.engine.write(g.code, &[0xc2, 0x28, 0x00, 0x0f, 0x05]).unwrap();
    let upper = g.stack + REGION;
    g.engine.map(upper, REGION, Prot::NONE).unwrap();
    g.engine.write(upper, &(g.code + 3).to_le_bytes()).unwrap();
    g.cpu.state_mut().gpr[reg::RSP] = upper;
    g.cpu.state_mut().gpr[reg::RAX] = 11;
    g.cpu.state_mut().gpr[reg::RCX] = 22;
    g.cpu.state_mut().gpr[reg::RDX] = 33;
    g.access_fault(g.code, upper, Access::Read);
    let state = g.cpu.state();
    assert_eq!((state.gpr[reg::RAX], state.gpr[reg::RCX], state.gpr[reg::RDX]), (11, 22, 33));
    assert_eq!(state.gpr[reg::RSP], upper);
    g.engine.protect(upper, Prot::RW).unwrap();
    assert_eq!(g.syscall(), g.code + 3);
    assert_eq!(g.cpu.state().gpr[reg::RSP], upper + 8 + 0x28);
}

#[test]
fn ret_imm_destination_fetch_fault_observes_completed_stack_adjustment() {
    let mut g = Guest::new(0x0440_0000);
    g.engine.write(g.code, &[0xc2, 0x18, 0x00]).unwrap();
    g.engine.write(g.data, &[0x0f, 0x05]).unwrap();
    g.engine.write(g.stack_top, &g.data.to_le_bytes()).unwrap();
    g.access_fault(g.data, g.data, Access::Execute);
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top + 8 + 0x18);
    g.engine.protect(g.data, Prot::RX).unwrap();
    assert_eq!(g.syscall(), g.data);
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top + 8 + 0x18);
}

#[test]
fn relocated_rip_load_fault_reports_original_pc_and_retries_without_replaying() {
    let mut g = Guest::new(0x0450_0000);
    let target = g.data + 0x200;
    g.engine.write(g.code, &rip_load_and_syscall(g.code, target)).unwrap();
    g.engine.write(target, &0xfedc_ba98_7654_3210_u64.to_le_bytes()).unwrap();
    g.engine.protect(g.data, Prot::NONE).unwrap();
    g.cpu.state_mut().gpr[reg::R10] = 0x1122_3344_5566_7788;
    g.cpu.state_mut().rflags = 0x202 | 0x45;
    g.access_fault(g.code, target, Access::Read);
    assert_eq!(g.cpu.state().gpr[reg::R10], 0x1122_3344_5566_7788);
    assert_eq!(g.cpu.state().rflags & ARITHMETIC_FLAGS, 0x45);
    g.engine.protect(g.data, Prot::R).unwrap();
    assert_eq!(g.syscall(), g.code + 7);
    assert_eq!(g.cpu.state().gpr[reg::R10], 0xfedc_ba98_7654_3210);
    assert_eq!(g.cpu.state().rflags & ARITHMETIC_FLAGS, 0x45);
}

#[test]
fn fetch_crossing_into_non_executable_mapping_keeps_instruction_start_pc() {
    let mut g = Guest::new(0x0460_0000);
    let pc = g.code + REGION - 3;
    let value = 0x8877_6655_4433_2211_u64;
    let mut bytes = vec![0x48, 0xb8]; // mov rax, imm64
    bytes.extend_from_slice(&value.to_le_bytes());
    bytes.extend_from_slice(&[0x0f, 0x05]);
    g.engine.write(pc, &bytes[..3]).unwrap();
    g.engine.write(g.data, &bytes[3..]).unwrap();
    g.cpu.state_mut().rip = pc;
    g.cpu.state_mut().gpr[reg::RAX] = 123;
    g.access_fault(pc, g.data, Access::Execute);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 123);
    g.engine.protect(g.data, Prot::RX).unwrap();
    assert_eq!(g.syscall(), pc + 10);
    assert_eq!(g.cpu.state().gpr[reg::RAX], value);
}

#[test]
fn rip_relative_positive_disp32_limit_is_relocated_without_sign_confusion() {
    let mut g = Guest::new(0x0480_0000);
    let page = g.code + 0x8000_0000;
    let target = page + 6; // target - next RIP == i32::MAX
    g.engine.map(page, REGION, Prot::RW).unwrap();
    let value = 0x0102_0304_0506_0708_u64;
    g.engine.write(target, &value.to_le_bytes()).unwrap();
    g.engine.write(g.code, &rip_load_and_syscall(g.code, target)).unwrap();
    assert_eq!(g.syscall(), g.code + 7);
    assert_eq!(g.cpu.state().gpr[reg::R10], value);
    assert_eq!(g.cpu.state().gpr[reg::RCX], g.code + 9);
}

#[test]
fn rip_relative_negative_disp32_limit_preserves_high_guest_pc() {
    let mut g = Guest::new(0x8490_0000);
    let page = 0x0490_0000;
    let target = page + 7; // target - next RIP == i32::MIN
    g.engine.map(page, REGION, Prot::RW).unwrap();
    let value = 0x8070_6050_4030_2010_u64;
    g.engine.write(target, &value.to_le_bytes()).unwrap();
    g.engine.write(g.code, &rip_load_and_syscall(g.code, target)).unwrap();
    assert_eq!(g.syscall(), g.code + 7);
    assert_eq!(g.cpu.state().gpr[reg::R10], value);
    assert_eq!(g.cpu.state().gpr[reg::RCX], g.code + 9);
}
