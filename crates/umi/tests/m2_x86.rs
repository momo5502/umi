//! P1 M2 behavior tests: x86 guests in compatibility mode, and x86 <-> x64 far transfers
//! (heaven's gate). Guest ranges 0x0200_0000..0x02F0_0000 (below 4 GiB, as x86 code requires).

use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use std::sync::Arc;
use umi::{reg, Access, Engine, Exit, Fault, Mode, Prot, Vcpu};

struct Guest {
    engine: Arc<Engine>,
    cpu: Vcpu,
    code: u64,
    stack_top: u64,
    labels: Vec<u64>,
}

/// 64 KiB code (RX), data (RW) and stack (RW) at `base`. `f` assembles `bits`-bit code at
/// `base`; labels it returns resolve to addresses. A second assembler (`f64`) may place 64-bit
/// code at base + 0x8000.
type Asm64<'a> = &'a dyn Fn(&mut CodeAssembler, u64) -> Vec<CodeLabel>;

fn guest(base: u64, f: impl FnOnce(&mut CodeAssembler, u64) -> Vec<CodeLabel>, f64: Option<Asm64>) -> Guest {
    let engine = Engine::new().expect("engine");
    let (code, data, stack) = (base, base + 0x1_0000, base + 0x2_0000);
    engine.map(code, 0x1_0000, Prot::RX).unwrap();
    engine.map(data, 0x1_0000, Prot::RW).unwrap();
    engine.map(stack, 0x1_0000, Prot::RW).unwrap();
    let mut labels = Vec::new();
    let mut a = CodeAssembler::new(32).unwrap();
    let ls = f(&mut a, data);
    let res = a.assemble_options(code, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
    engine.write(code, &res.inner.code_buffer).unwrap();
    labels.extend(ls.iter().map(|l| res.label_ip(l).unwrap()));
    if let Some(f64) = f64 {
        let mut a = CodeAssembler::new(64).unwrap();
        let ls = f64(&mut a, data);
        let res = a.assemble_options(code + 0x8000, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        engine.write(code + 0x8000, &res.inner.code_buffer).unwrap();
        labels.extend(ls.iter().map(|l| res.label_ip(l).unwrap()));
    }
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.set_mode(Mode::X86);
    let stack_top = stack + 0x1_0000 - 0x100;
    cpu.state_mut().rip = code;
    cpu.state_mut().gpr[reg::RSP] = stack_top;
    Guest { engine, cpu, code, stack_top, labels }
}

fn far_jmp(a: &mut CodeAssembler, sel: u16, off: u32) {
    let mut b = vec![0xEA];
    b.extend_from_slice(&off.to_le_bytes());
    b.extend_from_slice(&sel.to_le_bytes());
    a.db(&b).unwrap();
}

fn r32(g: &Guest, r: usize) -> u32 {
    g.cpu.state().gpr[r] as u32
}

#[test]
fn x86_decode_loop_and_sysenter() {
    let mut g = guest(
        0x0200_0000,
        |a, _| {
            let mut top = a.create_label();
            a.xor(eax, eax).unwrap();
            a.db(&[0x40]).unwrap(); // inc eax: a REX prefix in 64-bit mode
            a.mov(ecx, 1000).unwrap();
            a.set_label(&mut top).unwrap();
            a.add(eax, ecx).unwrap();
            a.dec(ecx).unwrap();
            a.jnz(top).unwrap();
            a.push(0x1234_5678u32 as i32).unwrap();
            a.pop(ebx).unwrap();
            a.sysenter().unwrap();
            vec![]
        },
        None,
    );
    match g.cpu.run() {
        Exit::Syscall { .. } => {}
        e => panic!("{e:?}"),
    }
    assert_eq!(r32(&g, reg::RAX), 1 + 1000 * 1001 / 2);
    assert_eq!(r32(&g, reg::RBX), 0x1234_5678);
    assert_eq!(r32(&g, reg::RSP), g.stack_top as u32);
    assert_eq!(g.cpu.mode(), Mode::X86);
}

#[test]
fn x86_calls_returns_and_indirect_branches() {
    let mut g = guest(
        0x0210_0000,
        |a, data| {
            let mut f = a.create_label();
            let mut h = a.create_label();
            let mut t0 = a.create_label();
            let mut t1 = a.create_label();
            let mut after_t = a.create_label();
            let mut after_call = a.create_label();
            a.xor(eax, eax).unwrap();
            a.push(7).unwrap();
            a.call(f).unwrap(); // f: ret 4
            a.set_label(&mut after_call).unwrap();
            // Indirect jmp through a table in data: [data + ecx*4].
            a.mov(ecx, 1).unwrap();
            a.jmp(dword_ptr(ecx * 4 + data as i32)).unwrap();
            a.set_label(&mut t0).unwrap();
            a.ud2().unwrap();
            a.set_label(&mut t1).unwrap();
            a.add(eax, 100).unwrap();
            a.set_label(&mut after_t).unwrap();
            // Indirect calls through a register and through memory.
            a.mov(edx, dword_ptr(data as u32 + 8)).unwrap();
            a.call(edx).unwrap();
            a.call(dword_ptr(data as u32 + 8)).unwrap();
            a.int(0x2e).unwrap();
            a.set_label(&mut f).unwrap();
            a.mov(ebx, dword_ptr(esp)).unwrap(); // guest-visible return address
            a.add(eax, dword_ptr(esp + 4)).unwrap();
            a.ret_1(4).unwrap();
            a.set_label(&mut h).unwrap();
            a.add(eax, 1000).unwrap();
            a.ret().unwrap();
            vec![t0, t1, h, after_call]
        },
        None,
    );
    let (t0, t1, h, after_call) = (g.labels[0], g.labels[1], g.labels[2], g.labels[3]);
    let table: Vec<u8> = [t0 as u32, t1 as u32, h as u32].iter().flat_map(|v| v.to_le_bytes()).collect();
    g.engine.write(g.code + 0x1_0000, &table).unwrap();
    assert_eq!(g.cpu.run(), Exit::Interrupt { vector: 0x2e, pc: g.cpu.state().rip - 2, next: g.cpu.state().rip });
    assert_eq!(r32(&g, reg::RAX), 7 + 100 + 2000);
    assert_eq!(r32(&g, reg::RBX), after_call as u32, "stack holds the guest return address");
    assert_eq!(r32(&g, reg::RSP), g.stack_top as u32);
}

#[test]
fn x86_fault_is_precise_and_retryable() {
    let mut g = guest(
        0x0220_0000,
        |a, _| {
            a.mov(ebx, 5).unwrap();
            a.mov(eax, dword_ptr(esi)).unwrap();
            a.add(eax, ebx).unwrap();
            a.sysenter().unwrap();
            vec![]
        },
        None,
    );
    let page = 0x0228_0000u64;
    g.cpu.state_mut().gpr[reg::RSI] = page;
    assert_eq!(g.cpu.run(), Exit::Fault { pc: g.code + 5, fault: Fault::Access { addr: page, access: Access::Read } });
    assert_eq!(g.cpu.mode(), Mode::X86);
    g.engine.map(page, 0x1000, Prot::RW).unwrap();
    g.engine.write(page, &37u32.to_le_bytes()).unwrap();
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(r32(&g, reg::RAX), 42);
}

#[test]
fn heavens_gate_round_trip() {
    // x86: jmp far 0x33:x64 ; (x64 runs, then retfq back to 0x23:back32) ; back32: int 2e
    let mut g = guest(
        0x0230_0000,
        |a, _| {
            let mut back = a.create_label();
            a.mov(ebx, 0x1111).unwrap();
            far_jmp(a, 0x33, 0x0230_8000);
            a.set_label(&mut back).unwrap();
            a.db(&[0x40]).unwrap(); // inc eax in x86 mode only
            a.int(0x2e).unwrap();
            vec![back]
        },
        Some(&|a, _| {
            // 64-bit: prove 64-bit execution, make a syscall, then return to 32-bit code.
            a.mov(rax, 0x1_0000_0000u64).unwrap();
            a.shr(rax, 32).unwrap(); // rax = 1
            a.syscall().unwrap();
            a.push(0x23).unwrap();
            a.push(0x0230_000C).unwrap(); // `back`: after mov ebx (5 bytes) + far jmp (7 bytes)
            a.db(&[0x48, 0xCB]).unwrap(); // retfq
            vec![]
        }),
    );
    let back = g.labels[0];
    assert_eq!(back, g.code + 12);
    match g.cpu.run() {
        Exit::Syscall { pc, .. } => assert_eq!(pc, 0x0230_8000 + 14),
        e => panic!("{e:?}"),
    }
    assert_eq!(g.cpu.mode(), Mode::X64);
    assert_eq!(g.cpu.state().gpr[reg::RAX], 1);
    match g.cpu.run() {
        Exit::Interrupt { vector: 0x2e, .. } => {}
        e => panic!("{e:?}"),
    }
    assert_eq!(g.cpu.mode(), Mode::X86);
    assert_eq!(r32(&g, reg::RAX), 2);
    assert_eq!(r32(&g, reg::RBX), 0x1111);
    assert_eq!(r32(&g, reg::RSP), g.stack_top as u32);
    assert!(g.cpu.stats.far_transfers >= 2);
}

#[test]
fn crossing_between_modes_reuses_the_translations_of_both() {
    // `shared` runs in both modes, reached indirectly from each: `mov eax, cs ; ret` reads 0x23
    // in x86 and 0x33 in x64. x86 calls it, far-calls x64 code that calls it too, and stops.
    let mut g = guest(
        0x0280_0000,
        |a, data| {
            a.mov(ebx, data as u32).unwrap();
            a.mov(esi, 0x0280_4000).unwrap();
            a.call(esi).unwrap();
            a.mov(dword_ptr(ebx + 8), eax).unwrap();
            a.call(fword_ptr(ebx)).unwrap();
            a.sysenter().unwrap();
            vec![]
        },
        Some(&|a, _| {
            a.mov(rsi, 0x0280_4000u64).unwrap();
            a.call(rsi).unwrap();
            a.mov(dword_ptr(rbx + 12), eax).unwrap();
            a.db(&[0xCB]).unwrap(); // retf: 32-bit operand size in 64-bit mode
            vec![]
        }),
    );
    g.engine.write(g.code + 0x4000, &[0x8C, 0xC8, 0xC3]).unwrap(); // mov eax, cs ; ret
    let mut ptr = 0x0280_8000u32.to_le_bytes().to_vec();
    ptr.extend_from_slice(&0x33u16.to_le_bytes());
    let data = g.code + 0x1_0000;
    g.engine.write(data, &ptr).unwrap();
    let pass = |g: &mut Guest, x86_cs: u8| {
        g.cpu.set_mode(Mode::X86);
        g.cpu.state_mut().rip = g.code;
        g.cpu.state_mut().gpr[reg::RSP] = g.stack_top;
        assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
        let mut seen = [0u8; 8];
        g.engine.read(data + 8, &mut seen).unwrap();
        assert_eq!(seen, [x86_cs, 0, 0, 0, 0x33, 0, 0, 0]);
    };
    pass(&mut g, 0x23);
    let translated = g.cpu.stats.blocks_translated;
    for _ in 0..3 {
        pass(&mut g, 0x23);
    }
    assert_eq!(g.cpu.stats.blocks_translated, translated);
    assert_eq!(g.cpu.stats.selector_flushes, 0);

    // Another x86 code selector drops the translations that read the old one.
    let flushes = g.cpu.stats.cache_flushes;
    g.cpu.set_code_selectors(0x23, 0x33);
    assert_eq!(g.cpu.stats.cache_flushes, flushes);
    g.cpu.set_code_selectors(0x1B, 0x33);
    assert_eq!(g.cpu.stats.cache_flushes, flushes + 1);
    pass(&mut g, 0x1B);

    // Other selectors are still translation-time constants.
    g.cpu.state_mut().sel[3] = 0x53;
    pass(&mut g, 0x1B);
    assert_eq!(g.cpu.stats.selector_flushes, 1);
}

#[test]
fn wow64_style_far_call_and_retf() {
    // x86: call far [ebx] (m16:32 -> 0x33:x64) ; x64 code: add eax, 5 ; retf (32-bit pops)
    let mut g = guest(
        0x0240_0000,
        |a, data| {
            a.mov(ebx, data as u32).unwrap();
            a.mov(eax, 1).unwrap();
            a.call(fword_ptr(ebx)).unwrap();
            a.add(eax, 10).unwrap();
            a.sysenter().unwrap();
            vec![]
        },
        Some(&|a, _| {
            a.add(eax, 5).unwrap();
            a.db(&[0xCB]).unwrap(); // retf: 32-bit operand size in 64-bit mode
            vec![]
        }),
    );
    let mut ptr = 0x0240_8000u32.to_le_bytes().to_vec();
    ptr.extend_from_slice(&0x33u16.to_le_bytes());
    g.engine.write(g.code + 0x1_0000, &ptr).unwrap();
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(g.cpu.mode(), Mode::X86);
    assert_eq!(r32(&g, reg::RAX), 16);
    assert_eq!(r32(&g, reg::RSP), g.stack_top as u32);
}

#[test]
fn iretd_and_bad_selector() {
    let mut g = guest(
        0x0250_0000,
        |a, _| {
            let mut target = a.create_label();
            a.stc().unwrap();
            a.pushfd().unwrap();
            a.clc().unwrap();
            a.push(0x23).unwrap();
            a.push(0x0250_0000 + 11).unwrap(); // target
            a.iretd().unwrap();
            a.set_label(&mut target).unwrap();
            a.mov(eax, 0).unwrap();
            a.adc(eax, 0).unwrap(); // CF restored by iretd
            let mut bad = a.create_label();
            a.set_label(&mut bad).unwrap();
            far_jmp(a, 0x2B, 0x1000); // a data selector: #GP
            vec![target, bad]
        },
        None,
    );
    assert_eq!(g.labels[0], g.code + 11);
    match g.cpu.run() {
        Exit::Fault { fault: Fault::GeneralProtection, pc } => assert_eq!(pc, g.labels[1]),
        e => panic!("{e:?}"),
    }
    assert_eq!(r32(&g, reg::RAX), 1);
    assert_eq!(r32(&g, reg::RSP), g.stack_top as u32);
}

#[test]
fn same_pc_in_both_modes() {
    let mut g = guest(
        0x0260_0000,
        |a, _| {
            a.db(&[0x31, 0xC0, 0x40, 0x90, 0x0F, 0x34]).unwrap(); // xor eax,eax ; (inc eax | rex nop) ; sysenter
            vec![]
        },
        None,
    );
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(r32(&g, reg::RAX), 1);
    g.cpu.set_mode(Mode::X64);
    g.cpu.state_mut().rip = g.code;
    // sysenter is invalid in 64-bit mode.
    assert_eq!(g.cpu.run(), Exit::Fault { pc: g.code + 4, fault: Fault::InvalidOpcode });
    assert_eq!(r32(&g, reg::RAX), 0, "x64 decodes 40 90 as a REX-prefixed nop");
}

#[cfg(target_os = "linux")]
fn host_data_selectors() -> (u16, u16) {
    let (ds_value, es_value): (u16, u16);
    unsafe {
        core::arch::asm!("mov {0:x}, ds", out(reg) ds_value, options(nomem, nostack, preserves_flags));
        core::arch::asm!("mov {0:x}, es", out(reg) es_value, options(nomem, nostack, preserves_flags));
    }
    (ds_value, es_value)
}

#[cfg(target_os = "linux")]
#[test]
fn x86_run_preserves_host_data_selectors() {
    let before = host_data_selectors();
    let mut g = guest(
        0x0270_0000,
        |a, _| {
            a.sysenter().unwrap();
            vec![]
        },
        None,
    );
    assert!(matches!(g.cpu.run(), Exit::Syscall { .. }));
    assert_eq!(host_data_selectors(), before);
}
