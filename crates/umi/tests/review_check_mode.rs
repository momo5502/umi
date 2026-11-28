use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::Arc;
use umi::{reg, Access, Engine, Exit, Fault, Prot, Vcpu};

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    main: u64,
    code: u64,
}

fn guest(base: u64) -> Guest {
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RX).unwrap();
    engine.map(base + 0x1000, 0x1000, Prot::RWX).unwrap();
    engine.map(base + 0x2_0000, 0x1_0000, Prot::RW).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().gpr[reg::RSP] = base + 0x2_ff00;
    Guest { engine, cpu, main: base, code: base + 0x1000 }
}

fn install_hot_loop(g: &Guest, rounds: u32) {
    let mut a = CodeAssembler::new(64).unwrap();
    let mut top = a.create_label();
    a.mov(esi, rounds).unwrap();
    a.mov(rdi, g.code + 1).unwrap();
    a.set_label(&mut top).unwrap();
    a.mov(rax, g.code).unwrap();
    a.call(rax).unwrap();
    a.add(dword_ptr(rdi), 1).unwrap();
    a.dec(esi).unwrap();
    a.jnz(top).unwrap();
    a.syscall().unwrap();
    g.engine.write(g.main, &a.assemble(g.main).unwrap()).unwrap();
    g.engine.write(g.code, &[0xb8, 0, 0, 0, 0, 0xc3]).unwrap();
}

fn run_hot_loop(g: &mut Guest, rounds: u32) {
    install_hot_loop(g, rounds);
    g.cpu.state_mut().rip = g.main;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
}

#[test]
fn post_store_check_refunds_the_unexecuted_budget_tail() {
    let mut g = guest(0x0ef0_0000);
    run_hot_loop(&mut g, 32);
    assert_eq!(g.cpu.stats.check_pages_entered, 1);

    let entry = g.code + 0x100;
    let mut a = CodeAssembler::new(64).unwrap();
    let mut immediate = a.create_label();
    let mut syscall = a.create_label();
    a.mov(byte_ptr(immediate), 7).unwrap();
    a.db(&[0xb8]).unwrap();
    a.set_label(&mut immediate).unwrap();
    a.dd(&[1]).unwrap();
    a.set_label(&mut syscall).unwrap();
    a.syscall().unwrap();
    let assembled = a.assemble_options(entry, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    let syscall = assembled.label_ip(&syscall).unwrap();
    g.engine.write(entry, &assembled.inner.code_buffer).unwrap();

    g.cpu.state_mut().rip = entry;
    g.cpu.state_mut().gpr[reg::RAX] = 0;
    g.cpu.set_budget(Some(2));
    assert_eq!(g.cpu.run(), Exit::BudgetExhausted);
    assert_eq!(g.cpu.state().rip, syscall, "the patched MOV must retire before the budget exit");
    assert_eq!(g.cpu.state().gpr[reg::RAX], 7);
}

#[test]
fn entry_mismatch_does_not_report_a_spurious_single_step() {
    let mut g = guest(0x0ef4_0000);
    run_hot_loop(&mut g, 32);
    assert_eq!(g.cpu.stats.check_pages_entered, 1);

    let entry = g.code + 0x400;
    let target_byte = entry + 6;
    let mut bytes = vec![0x88, 0x04, 0x25]; // mov byte ptr [abs32], al
    bytes.extend_from_slice(&(target_byte as u32).to_le_bytes());
    bytes.extend_from_slice(&[0xeb, 0xf7]); // jmp entry
    g.engine.write(entry, &bytes).unwrap();
    g.cpu.state_mut().rip = entry;
    // The patched address (high byte 0x80, sign-extended) is in kernel space: guaranteed to fault,
    // whatever the host process has mapped at low addresses.
    g.cpu.state_mut().gpr[reg::RAX] = 0x80;
    g.cpu.state_mut().rflags |= 0x100;

    assert_eq!(g.cpu.run(), Exit::SingleStep { pc: entry, next: entry + 7 });
    assert_eq!(g.cpu.run(), Exit::SingleStep { pc: entry + 7, next: entry });
    assert!(matches!(
        g.cpu.run(),
        Exit::Fault { pc, fault: Fault::Access { access: Access::Write, .. } } if pc == entry
    ), "the changed instruction must execute; a source-check miss is not a guest step");
}

#[test]
fn a_remapped_page_does_not_inherit_the_old_mappings_smc_history() {
    let mut g = guest(0x0ef8_0000);
    run_hot_loop(&mut g, 3);
    assert_eq!(g.cpu.stats.check_pages_entered, 0);

    g.engine.unmap(g.code).unwrap();
    g.engine.map(g.code, 0x1000, Prot::RWX).unwrap();
    run_hot_loop(&mut g, 1);
    assert_eq!(
        g.cpu.stats.check_pages_entered, 0,
        "a fresh mapping must earn its own check-mode threshold"
    );
}

#[test]
fn engine_write_republishes_check_page_targets_through_direct_and_ibl_links() {
    let mut g = guest(0x0efc_0000);
    run_hot_loop(&mut g, 32);
    assert_eq!(g.cpu.stats.check_pages_entered, 1);

    let direct = g.main + 0x100;
    let indirect = g.main + 0x200;
    let mut a = CodeAssembler::new(64).unwrap();
    a.call(g.code).unwrap();
    a.syscall().unwrap();
    g.engine.write(direct, &a.assemble(direct).unwrap()).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(rax, g.code).unwrap();
    a.call(rax).unwrap();
    a.syscall().unwrap();
    g.engine.write(indirect, &a.assemble(indirect).unwrap()).unwrap();

    for entry in [direct, indirect] {
        g.cpu.state_mut().rip = entry;
        assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
        assert_eq!(g.cpu.state().gpr[reg::RAX], 32);
    }

    g.engine.write(g.code + 1, &9u32.to_le_bytes()).unwrap();
    g.cpu.state_mut().rip = direct;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 9);

    g.engine.write(g.code + 1, &11u32.to_le_bytes()).unwrap();
    g.cpu.state_mut().rip = indirect;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.state().gpr[reg::RAX], 11);
}
