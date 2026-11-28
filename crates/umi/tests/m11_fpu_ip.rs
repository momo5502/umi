//! x87 instruction-pointer transparency: state saves report guest PCs, not cache addresses.
//! Ranges 0x0B20_0000..0x0B3F_0000 and 0x1_2B40_0000.

use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use umi::{reg, Engine, Exit, Mode, Prot, Vcpu};

/// What a native run would store as FXSAVE's FIP for an x87 instruction at `guest`: Intel records
/// it; AMD only does with an exception pending (so 0 here). Never a code-cache address.
fn expected_fxsave_fip(guest: u64) -> u64 {
    if umi::host::detect().vendor_str() == "AuthenticAMD" {
        0
    } else {
        guest
    }
}

fn guest(base: u64, bits: u32, f: impl FnOnce(&mut CodeAssembler) -> Vec<CodeLabel>) -> (std::sync::Arc<Engine>, Vcpu, Vec<u64>) {
    let engine = Engine::new().unwrap();
    engine.map(base, 0x1_0000, Prot::RX).unwrap();
    engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(bits).unwrap();
    let ls = f(&mut a);
    let res = a.assemble_options(base, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(base, &res.inner.code_buffer).unwrap();
    let labels = ls.iter().map(|l| res.label_ip(l).unwrap()).collect();
    let mut cpu = Vcpu::new(&engine).unwrap();
    if bits == 32 {
        cpu.set_mode(Mode::X86);
    }
    cpu.state_mut().rip = base;
    cpu.state_mut().gpr[reg::RSP] = base + 0x1_FF00;
    (engine, cpu, labels)
}

#[test]
fn x86_fnstenv_get_pc_trick_sees_the_guest_address() {
    // The classic shellcode idiom: fldz ; fnstenv [esp-12] ; pop eax  -> eax = address of fldz.
    let (_e, mut cpu, l) = guest(0x0B20_0000, 32, |a| {
        let mut fl = a.create_label();
        a.nop().unwrap();
        a.set_label(&mut fl).unwrap();
        a.fldz().unwrap();
        a.fnstenv(ptr(esp - 12)).unwrap();
        a.pop(eax).unwrap();
        a.sysenter().unwrap();
        vec![fl]
    });
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RAX] as u32, l[0] as u32);
}

#[test]
fn fxsave64_reports_the_guest_fip() {
    let base = 0x0B30_0000;
    let area = base + 0x1_0000;
    let (e, mut cpu, l) = guest(base, 64, |a| {
        let mut fl = a.create_label();
        a.set_label(&mut fl).unwrap();
        a.fld1().unwrap();
        a.mov(rbx, area).unwrap();
        a.fxsave64(ptr(rbx)).unwrap();
        a.fstp(st0).unwrap();
        a.syscall().unwrap();
        vec![fl]
    });
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    let mut fip = [0u8; 8];
    e.read(area + 8, &mut fip).unwrap();
    assert_eq!(u64::from_le_bytes(fip), expected_fxsave_fip(l[0]));
}

#[test]
fn saved_fip_survives_a_cache_flush() {
    let base = 0x0B38_0000;
    let area = base + 0x1_0000;
    let (e, mut cpu, l) = guest(base, 64, |a| {
        let mut fl = a.create_label();
        a.set_label(&mut fl).unwrap();
        a.fld1().unwrap();
        a.syscall().unwrap();
        a.mov(rbx, area).unwrap();
        a.fxsave64(ptr(rbx)).unwrap();
        a.syscall().unwrap();
        vec![fl]
    });
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    cpu.flush(); // the block holding fld1 is gone; the saved FIP must not point at stale cache
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    let mut fip = [0u8; 8];
    e.read(area + 8, &mut fip).unwrap();
    assert_eq!(u64::from_le_bytes(fip), expected_fxsave_fip(l[0]));
}

#[test]
fn saved_fip_can_be_normalized_before_moving_xsave_state() {
    let base = 0x0B3C_0000;
    let (_e, mut cpu, l) = guest(base, 64, |a| {
        let mut fl = a.create_label();
        a.set_label(&mut fl).unwrap();
        a.fld1().unwrap();
        a.syscall().unwrap();
        vec![fl]
    });
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    cpu.normalize_fip();
    let fip = u64::from_le_bytes(cpu.xsave_area()[8..16].try_into().unwrap());
    assert_eq!(fip, expected_fxsave_fip(l[0]));
}

#[test]
fn x86_fnsave_reports_fip_although_it_resets_the_fpu() {
    // 32-bit fnsave (108 bytes): FIP at +12. fnsave reinitializes the FPU after storing.
    let base = 0x0B28_0000;
    let area = base + 0x1_0000;
    let (e, mut cpu, l) = guest(base, 32, |a| {
        let mut fl = a.create_label();
        a.set_label(&mut fl).unwrap();
        a.fldpi().unwrap();
        a.mov(ebx, area as u32).unwrap();
        a.fnsave(ptr(ebx)).unwrap();
        a.sysenter().unwrap();
        vec![fl]
    });
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    let mut fip = [0u8; 4];
    e.read(area + 12, &mut fip).unwrap();
    assert_eq!(u32::from_le_bytes(fip), l[0] as u32);
}

#[test]
fn a_guest_fip_moved_to_another_vcpu_is_stored_whole() {
    // Code above 4 GiB: a 32-bit view of FIP would lose the address.
    let base = 0x1_2B40_0000;
    let area = base + 0x1_0000;
    let (e, mut first, l) = guest(base, 64, |a| {
        let mut fl = a.create_label();
        a.set_label(&mut fl).unwrap();
        a.fld1().unwrap();
        a.syscall().unwrap();
        a.mov(rbx, area).unwrap();
        a.fxsave64(ptr(rbx)).unwrap();
        a.syscall().unwrap();
        vec![fl]
    });
    assert!(matches!(first.run(), Exit::Syscall { .. }));
    first.normalize_fip();
    let state = *first.state();
    let mut second = Vcpu::new(&e).unwrap();
    let saved = first.xsave_area().to_vec();
    second.xsave_area().copy_from_slice(&saved);
    *second.state_mut() = state;
    assert!(matches!(second.run(), Exit::Syscall { .. }));
    let mut fip = [0u8; 8];
    e.read(area + 8, &mut fip).unwrap();
    assert_eq!(u64::from_le_bytes(fip), expected_fxsave_fip(l[0]));
}
