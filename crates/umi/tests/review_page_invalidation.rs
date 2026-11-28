use iced_x86::code_asm::*;
use umi::{reg, Engine, Exit, Prot, Vcpu};

fn run_ret(cpu: &mut Vcpu, engine: &Engine, entry: u64, stack: u64, sentinel: u64) {
    engine.write(stack, &sentinel.to_le_bytes()).unwrap();
    cpu.state_mut().rip = entry;
    cpu.state_mut().gpr[reg::RSP] = stack;
    assert!(matches!(cpu.run(), Exit::Syscall { pc, .. } if pc == sentinel));
}

#[test]
fn changing_the_next_page_keeps_a_one_byte_block_at_the_previous_page_end() {
    let base = 0x0e40_0000;
    let entry = base + 0x0fff;
    let sentinel = base + 0x0100;
    let stack = base + 0x2_8000;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x2000, Prot::RWX).unwrap();
    engine.map(base + 0x2_0000, 0x1_0000, Prot::RW).unwrap();
    engine.write(entry, &[0xc3]).unwrap();
    engine.write(sentinel, &[0x0f, 0x05]).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    run_ret(&mut cpu, &engine, entry, stack, sentinel);
    let (translated, invalidated) = (cpu.stats.blocks_translated, cpu.stats.blocks_invalidated);

    engine.write(base + 0x1100, &[0x90]).unwrap();
    run_ret(&mut cpu, &engine, entry, stack, sentinel);

    assert_eq!(cpu.stats.blocks_invalidated, invalidated, "one-byte RET does not read the next page");
    assert_eq!(cpu.stats.blocks_translated, translated, "unaffected RET block stays translated");
}

#[test]
fn killing_an_ibl_collision_does_not_reset_the_live_entry() {
    let base = 0x0e50_0000;
    let caller = base;
    let sentinel = base + 0x0100;
    let old = base + 0x1000;
    let live = old + 0x1_0000; // same low 16 bits, therefore the same IBL slot
    let stack = base + 0x3_8000;
    let engine = Engine::new().unwrap();
    for page in [base, old, live] {
        engine.map(page, 0x1000, Prot::RWX).unwrap();
    }
    engine.map(base + 0x3_0000, 0x1_0000, Prot::RW).unwrap();
    engine.write(sentinel, &[0x0f, 0x05]).unwrap();
    engine.write(old, &[0xb8, 1, 0, 0, 0, 0xc3]).unwrap();
    engine.write(live, &[0xb8, 2, 0, 0, 0, 0xc3]).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(rax, live).unwrap();
    a.call(rax).unwrap();
    a.syscall().unwrap();
    engine.write(caller, &a.assemble(caller).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();

    for (entry, expected) in [(old, 1), (live, 2)] {
        run_ret(&mut cpu, &engine, entry, stack, sentinel);
        assert_eq!(cpu.state().gpr[reg::RAX], expected);
    }
    for _ in 0..2 {
        cpu.state_mut().rip = caller;
        cpu.state_mut().gpr[reg::RSP] = stack;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        assert_eq!(cpu.state().gpr[reg::RAX], 2);
    }
    let (misses, translated) = (cpu.stats.ibl_misses, cpu.stats.blocks_translated);

    engine.write(old + 1, &9_u32.to_le_bytes()).unwrap();
    cpu.state_mut().rip = caller;
    cpu.state_mut().gpr[reg::RSP] = stack;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RAX], 2);
    assert_eq!(cpu.stats.ibl_misses, misses, "killing the collision must preserve live IBL entry");
    assert_eq!(cpu.stats.blocks_translated, translated, "caller and live target remain translated");
}

#[test]
fn guest_write_restores_a_direct_link_into_the_changed_page() {
    let base = 0x0e60_0000;
    let target = base + 0x1000;
    let stack = base + 0x2_8000;
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1000, Prot::RX).unwrap();
    engine.map(target, 0x1000, Prot::RWX).unwrap();
    engine.map(base + 0x2_0000, 0x10000, Prot::RW).unwrap();
    engine.write(target, &[0xb8, 1, 0, 0, 0, 0xc3]).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    let mut top = a.create_label();
    let mut skip_write = a.create_label();
    a.xor(ebx, ebx).unwrap();
    a.mov(ecx, 2).unwrap();
    a.set_label(&mut top).unwrap();
    let again = top;
    a.call(target).unwrap();
    a.add(ebx, eax).unwrap();
    a.cmp(ecx, 2).unwrap();
    a.jne(skip_write).unwrap();
    a.mov(dword_ptr(target + 1), 9).unwrap();
    a.set_label(&mut skip_write).unwrap();
    a.dec(ecx).unwrap();
    a.jnz(again).unwrap();
    a.syscall().unwrap();
    engine.write(base, &a.assemble(base).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = stack;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RBX], 10);
    assert!(cpu.stats.blocks_invalidated >= 1);
    assert_eq!(cpu.stats.cache_flushes, 0);
}
