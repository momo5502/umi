use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::Arc;
use umi::{reg, Access, Engine, Exit, Fault, Prot, Vcpu};

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    code: u64,
    stack_top: u64,
}

impl Guest {
    fn new(base: u64) -> Self {
        let engine = Engine::new().unwrap();
        engine.map(base, 0x2000, Prot::RWX).unwrap();
        engine.map(base + 0x2_0000, 0x1_0000, Prot::RW).unwrap();
        let mut cpu = Vcpu::new(&engine).unwrap();
        let stack_top = base + 0x2_ff00;
        cpu.state_mut().rip = base;
        cpu.state_mut().gpr[reg::RSP] = stack_top;
        Self { engine, cpu, code: base, stack_top }
    }

    fn assemble(&self, offset: u64, emit: impl FnOnce(&mut CodeAssembler) -> Vec<CodeLabel>) -> Vec<u64> {
        let mut a = CodeAssembler::new(64).unwrap();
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

#[test]
fn smc_instruction_boundary_change_obeys_retired_instruction_budget() {
    let mut g = Guest::new(0x0f00_0000);
    let labels = g.assemble(0, |a| {
        let mut patched = a.create_label();
        let mut syscall = a.create_label();
        a.mov(byte_ptr(rdi), 0x31).unwrap();
        a.set_label(&mut patched).unwrap();
        // MOV EAX,909090C0h becomes XOR EAX,EAX; NOP; NOP; NOP after the first-byte store.
        a.db(&[0xb8, 0xc0, 0x90, 0x90, 0x90]).unwrap();
        a.set_label(&mut syscall).unwrap();
        a.syscall().unwrap();
        vec![patched, syscall]
    });
    g.cpu.state_mut().gpr[reg::RDI] = labels[0];
    g.cpu.state_mut().gpr[reg::RAX] = 123;
    g.cpu.set_budget(Some(3));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().rip, labels[0] + 3);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0);
    assert_eq!(g.cpu.budget_left(), Some(0));
    g.cpu.set_budget(Some(3));
    assert_eq!(g.syscall(), labels[1]);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0);
    assert_eq!(g.cpu.budget_left(), Some(0));
}

#[test]
fn smc_tracks_second_source_page_of_a_cross_page_translation() {
    let mut g = Guest::new(0x0f10_0000);
    let entry = g.code + 0xffe;
    let mut bytes = vec![0x90, 0x90, 0xb8];
    bytes.extend_from_slice(&7_u32.to_le_bytes());
    bytes.extend_from_slice(&[0x0f, 0x05]);
    g.engine.write(entry, &bytes).unwrap();
    let writer = g.code + 0x200;
    g.assemble(0x200, |a| {
        a.mov(dword_ptr(rdi), 37).unwrap();
        a.jmp(entry).unwrap();
        vec![]
    });
    g.cpu.state_mut().rip = entry;
    assert_eq!(g.syscall(), entry + 7);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 7);
    g.cpu.state_mut().rip = writer;
    g.cpu.state_mut().gpr[reg::RDI] = entry + 3;
    assert_eq!(g.syscall(), entry + 7);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 37);
    assert_eq!(g.cpu.state().gpr[reg::RSP], g.stack_top);
}

#[test]
fn tracked_segment_lock_xadd_executes_once_and_preserves_result_flags() {
    let mut g = Guest::new(0x0f20_0000);
    g.assemble(0, |a| {
        a.lock().xadd(qword_ptr(rdi).gs(), rax).unwrap();
        a.syscall().unwrap();
        vec![]
    });
    let value = g.code + 0x300;
    g.engine.write(value, &u64::MAX.to_le_bytes()).unwrap();
    g.cpu.state_mut().gs_base = g.code;
    g.cpu.state_mut().gpr[reg::RDI] = 0x300;
    g.cpu.state_mut().gpr[reg::RAX] = 1;
    g.cpu.set_budget(Some(2));
    g.syscall();
    let mut bytes = [0; 8];
    g.engine.read(value, &mut bytes).unwrap();
    assert_eq!(u64::from_le_bytes(bytes), 0);
    assert_eq!(g.cpu.state().gpr[reg::RAX], u64::MAX);
    assert_eq!(g.cpu.state().rflags & 0x8d5, 0x55);
    assert_eq!(g.cpu.budget_left(), Some(0));
}

#[test]
fn tracked_rwx_code_does_not_change_neighbour_page_write_permissions() {
    let mut g = Guest::new(0x0f30_0000);
    let data = g.code + 0x2000;
    g.engine.map(data, 0x1000, Prot::RW).unwrap();
    g.assemble(0, |a| {
        a.mov(dword_ptr(rdi), 42).unwrap();
        a.mov(eax, dword_ptr(rdi)).unwrap();
        a.syscall().unwrap();
        vec![]
    });
    g.cpu.state_mut().gpr[reg::RDI] = data;
    g.syscall();
    assert_eq!(g.cpu.state().gpr[reg::RAX], 42);
    g.engine.protect(data, Prot::R).unwrap();
    g.cpu.state_mut().rip = g.code;
    g.cpu.state_mut().gpr[reg::RAX] = 7;
    assert_eq!(g.cpu.run(), Exit::Fault { pc: g.code, fault: Fault::Access { addr: data, access: Access::Write } });
    assert_eq!(g.cpu.state().gpr[reg::RAX], 7);
    let mut bytes = [0; 4];
    g.engine.read(data, &mut bytes).unwrap();
    assert_eq!(u32::from_le_bytes(bytes), 42);
}
