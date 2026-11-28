//! P1 M6: x64 guest code far (> 2 GiB) from the low code cache, like real 64-bit DLLs. Blocks get
//! a near-guest cache region, so RIP-relative operands stay native. Ranges 0x7E00_0000_0000+ and
//! 0x0A00_0000.

use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::Arc;
use umi::{reg, Engine, Exit, Fault, Prot, Vcpu};

fn setup(base: u64) -> (Arc<Engine>, Vcpu) {
    let engine = Engine::new().expect("engine");
    engine.map(base, 0x1_0000, Prot::RX).unwrap();
    engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    engine.map(base + 0x2_0000, 0x1_0000, Prot::RW).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = base + 0x2_FF00;
    (engine, cpu)
}

fn put_code(engine: &Engine, at: u64, f: impl FnOnce(&mut CodeAssembler) -> Vec<CodeLabel>) -> Vec<u64> {
    let mut a = CodeAssembler::new(64).unwrap();
    let ls = f(&mut a);
    let res = a.assemble_options(at, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(at, &res.inner.code_buffer).unwrap();
    ls.iter().map(|l| res.label_ip(l).unwrap()).collect()
}

#[test]
fn high_code_with_rip_relative_data_and_iat_calls() {
    let base = 0x7E00_1000_0000u64;
    let (engine, mut cpu) = setup(base);
    // A global and an "IAT" slot next to the code, both reached RIP-relatively.
    let ls = put_code(&engine, base, |a| {
        let mut helper = a.create_label();
        let mut top = a.create_label();
        let mut global = a.create_label();
        let mut iat = a.create_label();
        a.xor(eax, eax).unwrap();
        a.mov(ecx, 1000).unwrap();
        a.set_label(&mut top).unwrap();
        a.add(rax, qword_ptr(global)).unwrap(); // add rax, [rip+global]
        a.call(qword_ptr(iat)).unwrap(); // call [rip+iat]
        a.dec(ecx).unwrap();
        a.jnz(top).unwrap();
        a.lea(rbx, qword_ptr(global)).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut helper).unwrap();
        a.add(rax, 1).unwrap();
        a.ret().unwrap();
        a.set_label(&mut global).unwrap();
        a.dq(&[3]).unwrap();
        a.set_label(&mut iat).unwrap();
        a.dq(&[0]).unwrap();
        vec![helper, global, iat]
    });
    let (helper, global, iat) = (ls[0], ls[1], ls[2]);
    engine.write(iat, &helper.to_le_bytes()).unwrap();
    match cpu.run() {
        Exit::Syscall { .. } => {}
        e => panic!("{e:?}"),
    }
    assert_eq!(cpu.state().gpr[reg::RAX], 4000);
    assert_eq!(cpu.state().gpr[reg::RBX], global);
    assert!(cpu.stats.dispatcher_entries < 20, "linked inside the near region: {:?}", cpu.stats);
}

#[test]
fn faults_in_far_code_are_precise() {
    let base = 0x7E00_2000_0000u64;
    let (_engine, mut cpu) = setup(base);
    put_code(&_engine, base, |a| {
        a.mov(rbx, 1u64).unwrap();
        a.mov(rax, qword_ptr(rsi)).unwrap();
        vec![]
    });
    cpu.state_mut().gpr[reg::RSI] = 0x10;
    match cpu.run() {
        Exit::Fault { pc, fault: Fault::Access { addr: 0x10, .. } } => assert_eq!(pc, base + 10),
        e => panic!("{e:?}"),
    }
    assert_eq!(cpu.state().gpr[reg::RBX], 1);
}

#[test]
fn calls_between_low_and_high_code() {
    let high = 0x7E00_3000_0000u64;
    let low = 0x0A00_0000u64;
    let (engine, mut cpu) = setup(high);
    engine.map(low, 0x1_0000, Prot::RX).unwrap();
    put_code(&engine, low, |a| {
        a.add(rax, 100).unwrap();
        a.ret().unwrap();
        vec![]
    });
    put_code(&engine, high, |a| {
        let mut top = a.create_label();
        a.xor(eax, eax).unwrap();
        a.mov(ecx, 10).unwrap();
        a.mov(rdx, low).unwrap();
        a.set_label(&mut top).unwrap();
        a.call(rdx).unwrap(); // high -> low, ret low -> high
        a.dec(ecx).unwrap();
        a.jnz(top).unwrap();
        a.syscall().unwrap();
        vec![]
    });
    match cpu.run() {
        Exit::Syscall { .. } => {}
        e => panic!("{e:?}"),
    }
    assert_eq!(cpu.state().gpr[reg::RAX], 1000);
}
