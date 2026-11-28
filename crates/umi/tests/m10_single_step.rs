//! Virtual trap flag: the guest's TF single-steps the guest, never the host. Ranges 0x0B40_0000..
//! 0x0B70_0000.

use iced_x86::code_asm::*;
use umi::{reg, Engine, Exit, Mode, Prot, Vcpu};

const TF: u64 = 0x100;

fn guest(base: u64, bits: u32, f: impl FnOnce(&mut CodeAssembler)) -> (std::sync::Arc<Engine>, Vcpu) {
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1_0000, Prot::RX).unwrap();
    engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(bits).unwrap();
    f(&mut a);
    engine.write(base, &a.assemble(base).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    if bits == 32 {
        cpu.set_mode(Mode::X86);
    }
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = base + 0x1_FF00;
    (engine, cpu)
}

#[test]
fn popf_sets_tf_and_each_following_instruction_traps() {
    let base = 0x0B40_0000;
    let (_e, mut cpu) = guest(base, 64, |a| {
        let mut f = a.create_label();
        a.pushfq().unwrap();
        a.or(qword_ptr(rsp), TF as i32).unwrap();
        a.popfq().unwrap(); // TF on: the *next* instruction traps
        a.mov(eax, 1).unwrap();
        a.call(f).unwrap();
        a.syscall().unwrap();
        a.set_label(&mut f).unwrap();
        a.add(eax, 1).unwrap();
        a.ret().unwrap();
    });
    let mut steps = Vec::new();
    loop {
        match cpu.run() {
            Exit::SingleStep { pc, next } => {
                assert_eq!(cpu.state().rip, next);
                assert_ne!(cpu.state().rflags & TF, 0, "TF stays set");
                steps.push((pc - base, next - base));
            }
            Exit::Syscall { .. } => break,
            e => panic!("{e:?}"),
        }
    }
    // pushfq(1) or qword[rsp],imm32(8) popfq(1): mov eax,1 @10 ; call f @15 -> f @22 ;
    // add eax,1 (imm32 form) @22 ; ret @27 -> 20 ; (syscall @20 exits)
    assert_eq!(steps, vec![(10, 15), (15, 22), (22, 27), (27, 20)]);
    assert_eq!(cpu.state().gpr[reg::RAX], 2);
}

#[test]
fn pushf_sees_tf_and_clearing_it_stops_stepping() {
    let base = 0x0B50_0000;
    let (_e, mut cpu) = guest(base, 64, |a| {
        a.pushfq().unwrap();
        a.pop(rbx).unwrap();
        a.mov(edx, 3).unwrap();
        a.syscall().unwrap();
    });
    cpu.state_mut().rflags |= TF; // the embedder single-steps
    assert!(matches!(cpu.run(), Exit::SingleStep { .. })); // pushfq
    assert!(matches!(cpu.run(), Exit::SingleStep { .. })); // pop rbx
    assert_ne!(cpu.state().gpr[reg::RBX] & TF, 0, "pushf shows the virtual TF");
    cpu.state_mut().rflags &= !TF;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }), "no more traps once TF is clear");
    assert_eq!(cpu.state().gpr[reg::RDX], 3);
}

#[test]
fn x86_iret_with_tf_and_popfd_without() {
    let base = 0x0B60_0000;
    let (_e, mut cpu) = guest(base, 32, |a| {
        let mut target = a.create_label();
        a.pushfd().unwrap();
        a.or(dword_ptr(esp), TF as i32).unwrap();
        a.push(0x23).unwrap();
        a.push(0x1234_5678).unwrap(); // patched: target
        a.iretd().unwrap(); // TF on
        a.set_label(&mut target).unwrap();
        a.inc(eax).unwrap(); // traps
        a.pushfd().unwrap(); // traps
        a.and(dword_ptr(esp), !(TF as i32)).unwrap(); // traps
        a.popfd().unwrap(); // traps (TF was set before it), then off
        a.inc(eax).unwrap();
        a.sysenter().unwrap();
    });
    // Patch the `push imm32` placeholder to point at `inc eax` (right after iretd, 0xCF).
    let mut code = [0u8; 64];
    _e.read(base, &mut code).unwrap();
    let push = code.windows(5).position(|w| w == [0x68, 0x78, 0x56, 0x34, 0x12]).unwrap();
    let target = base + code.iter().position(|&b| b == 0xCF).unwrap() as u64 + 1;
    _e.write(base + push as u64 + 1, &(target as u32).to_le_bytes()).unwrap();
    let mut steps = 0;
    loop {
        match cpu.run() {
            Exit::SingleStep { .. } => steps += 1,
            Exit::Syscall { .. } => break,
            e => panic!("{e:?}"),
        }
    }
    assert_eq!(steps, 4);
    assert_eq!(cpu.state().gpr[reg::RAX] as u32, 2);
    assert_eq!(cpu.state().rflags & TF, 0);
}

#[test]
fn rep_string_instructions_step_per_iteration() {
    let base = 0x0B70_0000;
    let (e, mut cpu) = guest(base, 64, |a| {
        a.rep().movsb().unwrap();
        a.mov(rax, 1u64).unwrap();
        a.repe().cmpsb().unwrap();
        a.syscall().unwrap();
    });
    let (src, dst) = (base + 0x1_0000, base + 0x1_0100);
    e.write(src, b"abcdef").unwrap();
    {
        let s = cpu.state_mut();
        s.gpr[reg::RSI] = src;
        s.gpr[reg::RDI] = dst;
        s.gpr[reg::RCX] = 4;
        s.rflags |= TF;
    }
    let mut at_rep = 0;
    loop {
        match cpu.run() {
            Exit::SingleStep { pc, next } if pc == base => {
                if next == base {
                    at_rep += 1; // more iterations
                } else {
                    break;
                }
            }
            e => panic!("{e:?}"),
        }
    }
    assert_eq!(at_rep, 3, "4 iterations: 3 steps stay on the instruction, the 4th moves on");
    let mut b = [0u8; 4];
    e.read(dst, &mut b).unwrap();
    assert_eq!(&b, b"abcd");
    assert_eq!(cpu.state().gpr[reg::RCX], 0);
    // mov rax, 1 then repe cmpsb comparing "abcdef" with "abcd??": stops at the first mismatch.
    assert!(matches!(cpu.run(), Exit::SingleStep { .. })); // mov
    e.write(dst, b"abXd").unwrap();
    {
        let s = cpu.state_mut();
        s.gpr[reg::RSI] = src;
        s.gpr[reg::RDI] = dst;
        s.gpr[reg::RCX] = 4;
    }
    let mut iters = 0;
    loop {
        match cpu.run() {
            Exit::SingleStep { next, pc } => {
                iters += 1;
                if next != pc {
                    break;
                }
            }
            e => panic!("{e:?}"),
        }
    }
    assert_eq!(iters, 3, "a, b equal; X != c stops after the 3rd iteration");
    assert_eq!(cpu.state().gpr[reg::RCX], 1);
    assert_eq!(cpu.state().rflags & 0x40, 0, "ZF clear from the mismatch");
}
