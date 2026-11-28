//! S8: translation identity is (guest PC, mode). The same guest bytes at the same PC decode and
//! execute differently in 64-bit and compat mode, and a cache keyed by (pc, mode) dispatches each
//! mode to its own translation.
//!
//! Guest bytes: 31 C0 | 40 | 90 | 40 | 90
//!   x86:  xor eax,eax ; inc eax ; nop ; inc eax ; nop  -> eax = 2, 5 instructions
//!   x64:  xor eax,eax ; rex nop ; rex nop              -> eax = 0, 3 instructions
//! A minimal decode → re-encode translator (iced Decoder + BlockEncoder) builds both translations.

use crate::rt::*;
use iced_x86::code_asm::*;
use iced_x86::{BlockEncoder, BlockEncoderOptions, Decoder, DecoderOptions, Instruction, InstructionBlock};
use std::collections::HashMap;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Mode {
    X86,
    X64,
}

/// Translate guest bytes at `pc` (all one block) for `mode`, appending a mode-correct exit.
fn translate(mem: &mut LowMem, guest: &[u8], pc: u64, mode: Mode, ctx: u64, exit: u64) -> (u64, usize) {
    let bits = if mode == Mode::X64 { 64 } else { 32 };
    let mut dec = Decoder::with_ip(bits, guest, pc, DecoderOptions::NONE);
    let mut insns: Vec<Instruction> = Vec::new();
    while dec.can_decode() {
        insns.push(dec.decode());
    }
    let count = insns.len();
    // Exit sequence: record reason 1 and leave through the 64-bit exit stub.
    let mut a = CodeAssembler::new(bits).unwrap();
    if mode == Mode::X64 {
        a.mov(abs(ctx + OFF_REASON), 1).unwrap();
        a.jmp(exit).unwrap();
    } else {
        a.mov(dword_ptr((ctx + OFF_REASON) as u32), 1).unwrap();
        a.mov(dword_ptr((ctx + OFF_REASON + 4) as u32), 0).unwrap();
        let mut b = vec![0xEA];
        b.extend_from_slice(&(exit as u32).to_le_bytes());
        b.extend_from_slice(&0x33u16.to_le_bytes());
        a.db(&b).unwrap();
    }
    // Encode body + exit together at the final cache address.
    let tail = a.take_instructions();
    let host = mem.alloc(256, 16);
    let mut all = insns.clone();
    all.extend(tail);
    let block = InstructionBlock::new(&all, host);
    let res = BlockEncoder::encode(bits, block, BlockEncoderOptions::NONE).expect("encode");
    unsafe { core::ptr::copy_nonoverlapping(res.code_buffer.as_ptr(), host as *mut u8, res.code_buffer.len()) };
    (host, count)
}

pub fn run() -> bool {
    let caps = umi::host::detect();
    let mut mem = LowMem::new(1 << 20);
    let ctx = new_context(&mut mem, caps.xcr0);
    let ca = ctx as *mut Context as u64;
    let stubs = build_stubs(&mut mem, ca, true);
    let stack = mem.alloc(0x4000, 64) + 0x3F00;

    let guest = [0x31u8, 0xC0, 0x40, 0x90, 0x40, 0x90];
    const PC: u64 = 0x0040_1000; // the guest PC both translations claim

    let mut cache: HashMap<(u64, Mode), (u64, usize)> = HashMap::new();
    for mode in [Mode::X64, Mode::X86] {
        cache.insert((PC, mode), translate(&mut mem, &guest, PC, mode, ca, stubs.exit));
    }
    let (h64, n64) = cache[&(PC, Mode::X64)];
    let (h32, n32) = cache[&(PC, Mode::X86)];

    ctx.gpr[4] = stack;
    ctx.gpr[0] = 0xFFFF;
    ctx.rip = h64;
    let r64 = call_enter(&stubs);
    let eax64 = ctx.gpr[0] as u32;
    ctx.gpr[0] = 0xFFFF;
    let r32 = call_enter32(&stubs, ctx, h32 as u32);
    let eax32 = ctx.gpr[0] as u32;

    let pass = h64 != h32 && n64 == 3 && n32 == 5 && r64 == 1 && r32 == 1 && eax64 == 0 && eax32 == 2;
    println!(
        "  same pc {PC:#x}: x64 -> host {h64:#x} ({n64} insns, eax={eax64}); x86 -> host {h32:#x} ({n32} insns, eax={eax32})  {}",
        if pass { "PASS" } else { "FAIL" }
    );
    pass
}
