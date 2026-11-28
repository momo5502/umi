//! Segment selector virtualization: reads see guest selectors; FS/GS loads exit for the base.
//! Ranges 0x0B80_0000..0x0BF0_0000.

use iced_x86::code_asm::*;
use umi::{reg, Engine, Exit, Mode, Prot, Seg, Vcpu};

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
fn reads_see_guest_selectors() {
    let (_e, mut cpu) = guest(0x0B80_0000, 32, |a| {
        a.mov(eax, 0xFFFF_FFFFu32).unwrap();
        a.mov(ax, fs).unwrap(); // 16-bit: upper half kept
        a.mov(ebx, ss).unwrap(); // 32-bit: zero-extended
        a.mov(ecx, cs).unwrap();
        a.push(ds).unwrap();
        a.pop(edx).unwrap();
        a.sysenter().unwrap();
    });
    cpu.state_mut().sel[Seg::Fs as usize] = 0x53;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    let s = cpu.state();
    assert_eq!(s.gpr[reg::RAX] as u32, 0xFFFF_0053);
    assert_eq!(s.gpr[reg::RBX] as u32, 0x2B);
    assert_eq!(s.gpr[reg::RCX] as u32, 0x23, "CS of the x86 mode");
    assert_eq!(s.gpr[reg::RDX] as u32, 0x2B);
}

#[test]
fn changed_selectors_are_seen_by_existing_code() {
    let (_e, mut cpu) = guest(0x0B90_0000, 64, |a| {
        a.mov(eax, gs).unwrap();
        a.syscall().unwrap();
    });
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RAX], 0x2B);
    cpu.state_mut().sel[Seg::Gs as usize] = 0x1234;
    cpu.state_mut().rip = 0x0B90_0000;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RAX], 0x1234);
}

#[test]
fn fs_load_exits_for_the_base_and_flat_loads_continue() {
    let (_e, mut cpu) = guest(0x0BA0_0000, 32, |a| {
        a.mov(eax, 0x3B).unwrap();
        a.mov(fs, ax).unwrap(); // exits: the embedder supplies the base
        a.mov(eax, dword_ptr(0x10u32).fs()).unwrap();
        a.push(0x2B).unwrap();
        a.pop(ds).unwrap(); // flat: no exit
        a.mov(ebx, ds).unwrap();
        a.sysenter().unwrap();
    });
    match cpu.run() {
        Exit::SegmentLoad { seg: Seg::Fs, selector: 0x3B, pc, next } => {
            assert_eq!(pc, 0x0BA0_0005);
            assert_eq!(cpu.state().rip, next);
        }
        e => panic!("{e:?}"),
    }
    let teb = 0x0BA1_0000u64;
    _e.write(teb + 0x10, &77u32.to_le_bytes()).unwrap();
    cpu.state_mut().fs_base = teb;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RAX] as u32, 77);
    assert_eq!(cpu.state().gpr[reg::RBX] as u32, 0x2B);
    assert_eq!(cpu.state().sel[Seg::Fs as usize], 0x3B);
    assert_eq!(cpu.state().gpr[reg::RSP] as u32, 0x0BA1_FF00, "pop ds adjusted esp");
}
