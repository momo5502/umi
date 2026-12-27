//! P1 M3: segment virtualization. Guest fs:/gs: operands resolve against `CpuState::fs_base` /
//! `gs_base`; the host's own FS/GS (host TEB) are never used. Ranges 0x0280_0000..0x02F0_0000.

use iced_x86::code_asm::*;
use std::sync::Arc;
use umi::{reg, Access, Engine, Exit, Fault, Mode, Prot, Vcpu};

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    code: u64,
    /// A 64 KiB RW page range standing in for the guest TEB.
    teb: u64,
}

fn guest(base: u64, bits: u32, f: impl FnOnce(&mut CodeAssembler)) -> Guest {
    let engine = Engine::new().expect("engine");
    let (code, teb, stack) = (base, base + 0x1_0000, base + 0x2_0000);
    engine.map(code, 0x1_0000, Prot::RX).unwrap();
    engine.map(teb, 0x1_0000, Prot::RW).unwrap();
    engine.map(stack, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(bits).unwrap();
    f(&mut a);
    engine.write(code, &a.assemble(code).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    if bits == 32 {
        cpu.set_mode(Mode::X86);
    }
    cpu.state_mut().rip = code;
    cpu.state_mut().gpr[reg::RSP] = stack + 0xFF00;
    Guest { engine, cpu, code, teb }
}

fn put(g: &Guest, off: u64, v: u64) {
    g.engine.write(g.teb + off, &v.to_le_bytes()).unwrap();
}

fn get(g: &Guest, off: u64) -> u64 {
    let mut b = [0u8; 8];
    g.engine.read(g.teb + off, &mut b).unwrap();
    u64::from_le_bytes(b)
}

#[test]
fn x64_gs_teb_accesses() {
    let mut g = guest(0x0280_0000, 64, |a| {
        a.mov(rax, qword_ptr(0x30u64).gs()).unwrap(); // NtCurrentTeb(): self pointer, abs disp
        a.mov(rbx, qword_ptr(rax + 0x48)).unwrap(); // a normal access through the result
        a.mov(rcx, 2u64).unwrap();
        a.mov(rdx, qword_ptr(rcx * 8 + 0x100).gs()).unwrap(); // index, no base
        a.mov(r8, 0x200u64).unwrap();
        a.add(qword_ptr(r8 + 8).gs(), 5).unwrap(); // base + disp, read-modify-write, sets flags
        a.setz(r9b).unwrap(); // flags come from the rewritten add itself
        a.mov(qword_ptr(r8 + rcx * 4 + 0x10).gs(), rbx).unwrap(); // base + index + disp store
        a.syscall().unwrap();
    });
    let teb = g.teb;
    g.cpu.state_mut().gs_base = teb;
    put(&g, 0x30, teb);
    put(&g, 0x48, 0xAAAA);
    put(&g, 0x110, 0xBBBB);
    put(&g, 0x208, u64::MAX - 4); // + 5 -> 0, ZF
    g.cpu.state_mut().gpr[reg::R10] = 0x5151;
    let e = g.cpu.run();
    assert!(matches!(e, Exit::Syscall { .. }), "{e:?}");
    let s = *g.cpu.state();
    assert_eq!(s.gpr[reg::RAX], teb);
    assert_eq!(s.gpr[reg::RBX], 0xAAAA);
    assert_eq!(s.gpr[reg::RDX], 0xBBBB);
    assert_eq!(get(&g, 0x208), 0);
    assert_eq!(s.gpr[reg::R9] & 0xFF, 1, "ZF from the rewritten add");
    assert_eq!(get(&g, 0x218), 0xAAAA); // 0x200 + 2*4 + 0x10
    assert_eq!(s.gpr[reg::R10], 0x5151, "scratch registers are restored");
}

#[test]
fn x86_fs_teb_and_indirect_call() {
    // WoW64-style: mov eax, fs:[0x18] ; call dword fs:[0xC0]
    let mut g = guest(0x0290_0000, 32, |a| {
        let mut f = a.create_label();
        a.mov(eax, dword_ptr(0x18u32).fs()).unwrap();
        a.mov(esi, 4).unwrap();
        a.mov(ecx, dword_ptr(esi + 0x20).fs()).unwrap();
        a.call(dword_ptr(0xC0u32).fs()).unwrap();
        a.sysenter().unwrap();
        a.zero_bytes().unwrap();
        a.set_label(&mut f).unwrap();
        a.add(ecx, 1).unwrap();
        a.ret().unwrap();
    });
    let teb = g.teb;
    g.cpu.state_mut().fs_base = teb;
    put(&g, 0x18, teb);
    put(&g, 0x24, 41);
    // f follows the sysenter, the last two bytes before it.
    let f = {
        let mut b = [0u8; 64];
        g.engine.read(g.code, &mut b).unwrap();
        g.code + b.windows(2).position(|w| w == [0x0F, 0x34]).unwrap() as u64 + 2
    };
    put(&g, 0xC0, f);
    let e = g.cpu.run();
    assert!(matches!(e, Exit::Syscall { .. }), "{e:?}");
    assert_eq!(g.cpu.state().gpr[reg::RAX] as u32, teb as u32);
    assert_eq!(g.cpu.state().gpr[reg::RCX] as u32, 42);
}

#[test]
fn fault_through_gs_is_precise() {
    let mut g = guest(0x02A0_0000, 64, |a| {
        a.mov(rbx, 7u64).unwrap();
        a.mov(rax, qword_ptr(rdx).gs()).unwrap(); // gs_base + rdx: unmapped
        a.syscall().unwrap();
    });
    let unmapped = 0x02A8_0000u64;
    g.cpu.state_mut().gs_base = unmapped - 0x10;
    g.cpu.state_mut().gpr[reg::RDX] = 0x10;
    let before = *g.cpu.state();
    match g.cpu.run() {
        Exit::Fault { pc, fault: Fault::Access { addr, access: Access::Read } } => {
            assert_eq!(pc, g.code + 10);
            assert_eq!(addr, unmapped);
        }
        e => panic!("{e:?}"),
    }
    let after = *g.cpu.state();
    for r in 0..16 {
        if r != reg::RBX {
            assert_eq!(after.gpr[r], before.gpr[r], "gpr {r} must be restored after a fault in a segment rewrite");
        }
    }
    g.engine.map(unmapped, 0x1000, Prot::RW).unwrap();
    g.engine.write(unmapped, &99u64.to_le_bytes()).unwrap();
    let e = g.cpu.run();
    assert!(matches!(e, Exit::Syscall { .. }), "{e:?}");
    assert_eq!(g.cpu.state().gpr[reg::RAX], 99);
}

#[test]
fn implicit_register_users_get_a_free_scratch() {
    // `mul` uses rax/rdx implicitly; `cmpxchg` uses rax. The scratch must avoid them.
    let mut g = guest(0x02B0_0000, 64, |a| {
        a.mov(eax, 6).unwrap();
        a.mul(qword_ptr(0x40u64).gs()).unwrap(); // rdx:rax = 6 * [gs:0x40]
        a.mov(rcx, 0x77u64).unwrap();
        a.mov(rax, 0x10u64).unwrap();
        a.cmpxchg(qword_ptr(0x48u64).gs(), rcx).unwrap(); // [gs:48] == 0x10 -> store 0x77
        a.syscall().unwrap();
    });
    let teb = g.teb;
    g.cpu.state_mut().gs_base = teb;
    put(&g, 0x40, 7);
    put(&g, 0x48, 0x10);
    let e = g.cpu.run();
    assert!(matches!(e, Exit::Syscall { .. }), "{e:?}");
    assert_eq!(get(&g, 0x48), 0x77);
    assert_eq!(g.cpu.state().gpr[reg::RDX], 0);
}

#[test]
fn far_pointer_through_fs() {
    // jmp far fs:[0x10] from x86 code into x64 code at code+0x100.
    let mut g = guest(0x02C0_0000, 32, |a| {
        a.jmp(fword_ptr(0x10u32).fs()).unwrap();
    });
    let mut x64 = CodeAssembler::new(64).unwrap();
    x64.mov(rax, 0x1_2345_6789u64).unwrap();
    x64.syscall().unwrap();
    g.engine.write(g.code + 0x100, &x64.assemble(g.code + 0x100).unwrap()).unwrap();
    let teb = g.teb;
    g.cpu.state_mut().fs_base = teb;
    let mut ptr = ((g.code + 0x100) as u32).to_le_bytes().to_vec();
    ptr.extend_from_slice(&0x33u16.to_le_bytes());
    g.engine.write(teb + 0x10, &ptr).unwrap();
    let e = g.cpu.run();
    assert!(matches!(e, Exit::Syscall { .. }), "{e:?}");
    assert_eq!(g.cpu.mode(), Mode::X64);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 0x1_2345_6789);
}

#[test]
fn pop_to_gs_rsp_uses_the_incremented_rsp() {
    // pop qword gs:[rsp]: the destination address is computed after RSP += 8.
    let mut g = guest(0x02D0_0000, 64, |a| {
        a.push(0x4242).unwrap();
        a.pop(qword_ptr(rsp).gs()).unwrap();
        a.syscall().unwrap();
    });
    let teb = g.teb;
    g.cpu.state_mut().gs_base = teb;
    let sp0 = g.cpu.state().gpr[reg::RSP];
    // gs:[rsp_after] = teb + sp0, which must lie inside the RW mapping for the test: shift gs.
    g.cpu.state_mut().gs_base = teb.wrapping_sub(sp0) + 0x100;
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(get(&g, 0x100), 0x4242);
    assert_eq!(g.cpu.state().gpr[reg::RSP], sp0);
}

#[test]
fn x64_gs_with_32bit_address_size_override() {
    // Regression test for `apphelp.dll` / Win64 TEB reads using 0x65 0x67:
    //   65 67 48 8b 00          mov rax, qword ptr gs:[eax]
    //   65 67 48 8b 54 8b 10    mov rdx, qword ptr gs:[ebx + ecx*4 + 0x10]
    //   65 67 48 89 45 20       mov qword ptr gs:[ebp + 0x20], rax
    //   0f 05                   syscall
    let engine = Engine::new().expect("engine");
    let (code, teb, stack) = (0x02E0_0000u64, 0x02E1_0000u64, 0x02E2_0000u64);
    engine.map(code, 0x1_0000, Prot::RX).unwrap();
    engine.map(teb, 0x1_0000, Prot::RW).unwrap();
    engine.map(stack, 0x1_0000, Prot::RW).unwrap();
    let bytes: &[u8] = &[
        0x65, 0x67, 0x48, 0x8B, 0x00, // mov rax, qword ptr gs:[eax]
        0x65, 0x67, 0x48, 0x8B, 0x54, 0x8B, 0x10, // mov rdx, qword ptr gs:[ebx + ecx*4 + 0x10]
        0x65, 0x67, 0x48, 0x89, 0x45, 0x20, // mov qword ptr gs:[ebp + 0x20], rax
        0x0F, 0x05, // syscall
    ];
    engine.write(code, bytes).unwrap();
    engine.write(teb + 0x30, &0x1122_3344_5566_7788u64.to_le_bytes()).unwrap();
    engine.write(teb + 0x118, &0xAABB_CCDD_EEFF_0011u64.to_le_bytes()).unwrap();

    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = code;
    cpu.state_mut().gpr[reg::RSP] = stack + 0xFF00;
    cpu.state_mut().gs_base = teb;
    // Upper 32 bits must be ignored by 0x67 32-bit addressing.
    cpu.state_mut().gpr[reg::RAX] = 0xDEAD_BEEF_0000_0030;
    cpu.state_mut().gpr[reg::RBX] = 0xCAFE_BABE_0000_0100;
    cpu.state_mut().gpr[reg::RCX] = 0x1234_5678_0000_0002;
    cpu.state_mut().gpr[reg::RBP] = 0xFFFF_FFFF_0000_0200;
    cpu.state_mut().gpr[reg::R8] = 0x5A5A_5A5A_5A5A_5A5A;

    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    assert_eq!(cpu.state().gpr[reg::RAX], 0x1122_3344_5566_7788);
    assert_eq!(cpu.state().gpr[reg::RDX], 0xAABB_CCDD_EEFF_0011);
    assert_eq!(cpu.state().gpr[reg::R8], 0x5A5A_5A5A_5A5A_5A5A);
    let mut stored = [0u8; 8];
    engine.read(teb + 0x220, &mut stored).unwrap();
    assert_eq!(u64::from_le_bytes(stored), 0x1122_3344_5566_7788);
}

#[test]
fn x64_gs_32bit_address_override_fault_recovers_all_gprs() {
    let engine = Engine::new().expect("engine");
    let (code, stack) = (0x02E5_0000u64, 0x02E6_0000u64);
    engine.map(code, 0x1_0000, Prot::RX).unwrap();
    engine.map(stack, 0x1_0000, Prot::RW).unwrap();
    // mov rax, qword ptr gs:[eax] ; syscall
    engine.write(code, &[0x65, 0x67, 0x48, 0x8B, 0x00, 0x0F, 0x05]).unwrap();

    let mut cpu = Vcpu::new(&engine).unwrap();
    let unmapped = 0x02E8_0000u64;
    cpu.state_mut().rip = code;
    cpu.state_mut().gpr[reg::RSP] = stack + 0xFF00;
    cpu.state_mut().gs_base = unmapped - 0x30;
    cpu.state_mut().gpr[reg::RAX] = 0xDEAD_BEEF_0000_0030;
    cpu.state_mut().gpr[reg::RCX] = 0x1111_2222_3333_4444;
    let before = *cpu.state();

    match cpu.run() {
        Exit::Fault { pc, fault: Fault::Access { addr, access: Access::Read } } => {
            assert_eq!(pc, code);
            assert_eq!(addr, unmapped);
        }
        e => panic!("{e:?}"),
    }
    let after = *cpu.state();
    for r in 0..16 {
        assert_eq!(after.gpr[r], before.gpr[r], "gpr {r} must be restored on fault");
    }
}
