use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::{Arc, Barrier};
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

#[test]
fn a_second_writer_cannot_publish_while_the_first_smc_retry_owns_the_writable_page() {
    const COPY_SIZE: u64 = 32 * 1024 * 1024;
    const PAGE: u64 = 0x1000;
    let code = 0x1200_0000;
    let target = 0x2000_0000;
    let source = 0x2400_0000;
    let data = 0x2800_0000;
    let stacks = 0x2810_0000;
    let (publication, result) = (data, data + 4);

    let engine = Engine::new().unwrap();
    engine.map(code, 0x3000, Prot::RX).unwrap();
    engine.map(target, COPY_SIZE, Prot::RWX).unwrap();
    engine.map(source, COPY_SIZE, Prot::RW).unwrap();
    engine.map(data, PAGE, Prot::RW).unwrap();
    engine.map(stacks, 0x2_0000, Prot::RW).unwrap();

    let function = [0xb8, 1, 0, 0, 0, 0xc3];
    engine.write(target, &function).unwrap();
    engine.write(source, &function).unwrap();
    engine.write(source + PAGE, &[0xa5]).unwrap();

    let warm = code;
    let writer_b = code + 0x1000;
    let writer_a = code + 0x2000;
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(rax, target).unwrap();
    a.call(rax).unwrap();
    a.syscall().unwrap();
    engine.write(warm, &a.assemble(warm).unwrap()).unwrap();

    let mut a = CodeAssembler::new(64).unwrap();
    let mut spin = a.create_label();
    a.set_label(&mut spin).unwrap();
    let again = spin;
    a.cmp(byte_ptr(target + PAGE), 0xa5).unwrap();
    a.jne(again).unwrap();
    a.mov(dword_ptr(target + 1), 9).unwrap();
    a.mov(dword_ptr(publication), 1).unwrap();
    a.mov(rax, target).unwrap();
    a.call(rax).unwrap();
    a.mov(dword_ptr(result), eax).unwrap();
    a.syscall().unwrap();
    engine.write(writer_b, &a.assemble(writer_b).unwrap()).unwrap();

    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(rsi, source).unwrap();
    a.mov(rdi, target).unwrap();
    a.mov(rcx, COPY_SIZE).unwrap();
    a.rep().movsb().unwrap();
    a.syscall().unwrap();
    engine.write(writer_a, &a.assemble(writer_a).unwrap()).unwrap();

    let mut cpu_a = Vcpu::new(&engine).unwrap();
    cpu_a.state_mut().rip = writer_a;
    cpu_a.state_mut().gpr[reg::RSP] = stacks + 0xff00;

    let start = Arc::new(Barrier::new(2));
    let peer_engine = engine.clone();
    let peer_start = start.clone();
    let peer = std::thread::spawn(move || {
        let mut cpu = Vcpu::new(&peer_engine).unwrap();
        cpu.state_mut().rip = warm;
        cpu.state_mut().gpr[reg::RSP] = stacks + 0x1_ff00;
        let hook = cpu.add_exec_hook(writer_b, writer_b + 1);
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        assert_eq!(cpu.state().gpr[reg::RAX], 1);
        cpu.state_mut().rip = writer_b;
        assert!(matches!(cpu.run(), Exit::Hook { pc } if pc == writer_b));
        peer_start.wait();
        let exit = loop {
            let exit = cpu.run();
            if !matches!(exit, Exit::Hook { pc } if pc == writer_b) {
                break exit;
            }
        };
        cpu.remove_exec_hook(hook);
        assert!(matches!(exit, Exit::Syscall { .. }));
    });

    start.wait();
    assert!(matches!(cpu_a.run(), Exit::Syscall { .. }));
    peer.join().unwrap();

    let mut values = [0; 8];
    engine.read(publication, &mut values).unwrap();
    assert_eq!(u32::from_le_bytes(values[..4].try_into().unwrap()), 1);
    assert_eq!(
        u32::from_le_bytes(values[4..].try_into().unwrap()),
        9,
        "the second writer published before the first writer invalidated the stale translation"
    );
}
