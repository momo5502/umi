//! Block translator: decode a guest basic block, copy ordinary instructions verbatim, rewrite the
//! sensitive ones (ARCHITECTURE §5), and record per-instruction recovery metadata (§10).
//!
//! x64 blocks are emitted as 64-bit code; x86 blocks as 32-bit code that runs natively in
//! compatibility mode (S3) and leaves through a far jump to the 64-bit exit stub.
//!
//! Emitted layout of a block:
//!   body:   copied instructions, rewritten sequences, link jumps (E9/0F8x rel32, patchable)
//!   stubs:  per link site, `reason = LINK|site<<8 ; -> exit` (initial link-jump target)
//!   data:   guest return addresses pushed by translated calls

use crate::context::*;
use crate::state::{Access, CoverageMode, Exit, Fault, Mode, TrapInsn};
use iced_x86::code_asm::*;
use iced_x86::{
    BlockEncoderOptions, Code, ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, MemoryOperand, MemorySize, Mnemonic,
    OpKind, Register,
};

pub const MAX_BLOCK_INSNS: usize = 64;
const PAGE: u64 = 0x1000;

/// Fault-recovery metadata for one emitted host instruction.
#[derive(Clone, Copy, Debug)]
pub struct Meta {
    /// Guest instruction this host instruction belongs to. A fault here means the guest
    /// instruction faulted, with state as before it. 0 = not a guest instruction (stubs, data).
    pub guest_pc: u64,
    /// Bitmask of spill slots (SPILL_RAX/RCX/RDX) whose registers currently hold scratch values and
    /// must be restored from the context on a fault.
    pub restore: u8,
    /// GPR index holding the scratch of a segment rewrite (restored from SPILL_SEG on a fault), or
    /// NO_SEG.
    pub seg: u8,
}

pub const NO_SEG: u8 = 0xFF;

#[derive(Clone, Copy, Debug)]
pub enum SiteKind {
    /// Direct branch to `target`; patched to jump straight to the target's translation.
    Link { target: u64 },
    /// Exit to the embedder with this exit; `rip` is set to `resume`.
    Exit { exit: Exit, resume: u64 },
    /// A far transfer (far jmp/call, retf, iret), emulated by the dispatcher.
    Far { ins: Instruction },
    /// A segment register load (`mov sreg, r/m`, `pop sreg`), emulated by the dispatcher.
    SegLoad { ins: Instruction },
    /// `popf` (always) and `pushf` (while single-stepping), emulated so TF stays virtual.
    Flags { ins: Instruction },
    /// An x87/SSE state save that just ran natively: its saved FIP is a code-cache address, which
    /// the dispatcher rewrites to the guest PC.
    FipFixup { ins: Instruction },
    /// Block-entry budget check failed: the block at `pc` needs `n` more instructions than remain.
    /// Nothing of the block has executed.
    Budget { pc: u64, n: usize },
    /// A check-mode source check failed: the block's guest bytes in `[lo, hi)` changed. Resume at
    /// `pc` (the block start, or the instruction after the store that changed them).
    /// `entry`: the block-entry check (no guest instruction ran); otherwise a post-store check, and
    /// `tail` charged guest instructions of the block did not run (0 for an uncounted block).
    CheckFail { pc: u64, lo: u64, hi: u64, entry: bool, tail: usize },
    /// Block-entry stop poll saw a stop request. Nothing of the block has executed.
    Stop { pc: u64 },
    /// Basic-block hook at the block's entry, after its checks and budget charge: report
    /// `Exit::Block`; the block continues at `body` (a host address; an offset into the block's
    /// code until it is placed).
    BlockHook { pc: u64, size: u32, insns: u32, body: u64 },
    /// Memory watch: the instruction `ins` may access watched memory. Nothing of it has run.
    /// `tail`: charged guest instructions of the block from `ins` on (0 for an uncounted block);
    /// `cont`: guest instructions of the block after `ins`; `reported`: the block was reported
    /// to a basic-block hook.
    MemWatch { ins: Instruction, tail: usize, cont: usize, reported: bool },
}

#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub kind: SiteKind,
    /// Address of the rel32 field to patch (Link sites only).
    pub patch: u64,
    /// Mode of the block containing the site (link targets are in the same mode).
    pub mode: Mode,
    /// The unlinked rel32 (to the site's dispatcher stub), recorded when the site is first patched.
    /// (It can legitimately be 0: a stub right behind its jump.)
    pub orig: Option<i32>,
}

pub struct Block {
    pub guest_pc: u64,
    pub mode: Mode,
    /// Where the block's code starts (its IBL prologue); offsets are relative to this.
    pub start: u64,
    /// The normal entry (links, dispatcher).
    pub host: u64,
    pub size: u32,
    /// Host offset of each emitted instruction; parallel to `metas`.
    pub offsets: Vec<u32>,
    pub metas: Vec<Meta>,
    /// No longer reachable (its code changed); kept until the next full flush.
    pub dead: bool,
    /// End of the guest bytes it was translated from (exclusive; 0 = none, e.g. a hook-only block).
    pub source_end: u64,
    /// Checked code: the source bytes as translated (empty otherwise).
    pub snapshot: Vec<u8>,
    /// Guest instructions of the block in order (what a counted block charges at entry).
    pub guest_pcs: Vec<u64>,
    /// Whether the block charges the instruction budget at entry.
    pub counted: bool,
}

impl Block {
    /// Recovery metadata for a host PC inside this block.
    pub fn meta_at(&self, host_pc: u64) -> Option<Meta> {
        let off = host_pc.checked_sub(self.start)? as u32;
        let i = self.offsets.partition_point(|&o| o <= off).checked_sub(1)?;
        Some(self.metas[i])
    }
}

#[derive(Clone, Copy, Debug)]
pub enum CoverageTarget {
    /// Record a covered block entry by storing 1 into a per-block byte slot.
    Block,
    /// Record an AFL-style edge transition into a fixed `EDGE_MAP_SIZE` map at `map_base`.
    Edge { map_base: u64, cur_loc: u32 },
}

/// Everything the translator needs from its vCPU.
pub struct Env<'a> {
    pub ctx: u64,
    pub exit_stub: u64,
    pub ibl_table: u64,
    /// The code cache bounds, for the RIP-relative reach check.
    pub cache_lo: u64,
    pub cache_hi: u64,
    /// Returns whether `[addr, addr+len)` is mapped executable guest memory.
    pub executable: &'a dyn Fn(u64, u64) -> bool,
    /// Index the next new site will get.
    pub first_site: usize,
    pub policy: &'a Policy,
    pub coverage: Option<CoverageTarget>,
    /// Translate the block at this PC without its execution hook (the hook already fired).
    pub skip_hook_at: Option<u64>,
    /// Translate the block without its basic-block hook (the hook already fired).
    pub skip_block_hook: bool,
    /// Translate the instruction at this PC without its memory watch check (it was checked).
    pub skip_mem_at: Option<u64>,
    /// A one-instruction step: like single-step translation (no direct links or IBL hits), so
    /// the dispatcher sees the instruction complete.
    pub step: bool,
    /// Instruction limit for this block (MAX_BLOCK_INSNS, or less for a budget tail).
    pub max_insns: usize,
    /// Checked code: the block's source page is writable without protection, so the block checks its
    /// source bytes against a snapshot at entry and after every store it makes.
    pub checked: bool,
    /// Guest selector values (CS included) baked into translated selector reads; any change
    /// flushes the cache.
    pub selectors: [u16; 6],
}

/// Translation policy: what the vCPU wants instrumented. Hook and trap changes drop the affected
/// translations; any other change flushes the cache.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Policy {
    /// Emit budget and stop checks at every block entry.
    pub counted: bool,
    /// Exit before every instruction.
    pub global_hook: bool,
    /// Exit before instructions in these [start, end) ranges.
    pub hooks: Vec<(u64, u64)>,
    /// Exit with `Exit::Block` at the entry of every block.
    pub block_hook: bool,
    pub coverage_mode: CoverageMode,
    pub coverage_ranges: Vec<(u64, u64)>,
    /// Check data accesses against the vCPU's watched pages (see `MemClass`).
    pub mem_watch: bool,
    /// Instructions that exit instead of executing natively.
    pub traps: Vec<TrapInsn>,
    /// The guest's TF is set: one-instruction blocks, no direct links or IBL hits, so every
    /// instruction returns to the dispatcher (which reports `Exit::SingleStep`).
    pub single_step: bool,
}

impl Policy {
    pub fn hooked(&self, pc: u64) -> bool {
        self.global_hook || self.hooks.iter().any(|&(s, e)| pc >= s && pc < e)
    }
}

const SUB_MARK: i32 = -0x5EAD_0001;
const ADD_MARK: i32 = 0x5EAD_0002;

pub struct Output {
    pub code: Vec<u8>,
    /// Absolute disp32 of the block-coverage store, patched before the block is published.
    pub coverage_slot_offset: Option<usize>,
    pub offsets: Vec<u32>,
    pub metas: Vec<Meta>,
    /// New sites, with `patch` as an offset into `code` (rebased by the caller).
    pub sites: Vec<Site>,
    pub guest_pcs: Vec<u64>,
    pub counted: bool,
    /// Offset of the normal entry (after the IBL check prologue at offset 0).
    pub entry_offset: u32,
    /// End of the guest source bytes the block was translated from (exclusive; 0 = none).
    pub source_end: u64,
    /// Checked code: the source bytes `[pc, source_end)` as translated.
    pub snapshot: Vec<u8>,
    /// The block contains an instruction that `Policy::traps` can select.
    pub trappable: bool,
}

const R_RCX: u8 = 1 << SPILL_RCX;
/// RAX and RCX hold scratch values (the IBL's registers): a fault restores both.
const R_AC: u8 = (1 << SPILL_RAX) | (1 << SPILL_RCX);

struct Em<'a> {
    a: CodeAssembler,
    metas: Vec<Meta>,
    env: &'a Env<'a>,
    mode: Mode,
    /// Link sites: (rel32-carrying instruction label, stub label, site, id).
    links: Vec<(CodeLabel, CodeLabel, SiteKind, usize)>,
    exits: Vec<(SiteKind, usize)>,
    next_site: usize,
    /// Constants: (label, value).
    consts: Vec<(CodeLabel, u64)>,
    /// The block's normal entry, after the IBL prologue.
    entry: Option<CodeLabel>,
    /// End of the guest bytes decoded for this block (exclusive).
    source_end: u64,
    /// Checked blocks: the guest bytes the block is decoded from, copied once: `[pc, end of pc's
    /// page + 15)` (or to the page end if the next page isn't executable). They become the block's
    /// snapshot, so another vCPU's store can't slip in between decoding and snapshotting. Other
    /// blocks decode guest memory in place.
    source: Vec<u8>,
    /// Check-mode source checks: (stub label, resume label, check from, resume pc on failure).
    checks: Vec<(CodeLabel, CodeLabel, u64, u64, bool)>,
    /// The block contains an instruction `Policy::traps` can select (so trap changes affect it).
    trappable: bool,
    /// Where the block continues after its basic-block hook exit.
    block_body: Option<CodeLabel>,
    coverage_store: Option<CodeLabel>,
}

impl<'a> Em<'a> {
    fn new(env: &'a Env<'a>, mode: Mode) -> Self {
        Self {
            a: CodeAssembler::new(mode.bitness()).unwrap(),
            metas: Vec::new(),
            env,
            mode,
            links: Vec::new(),
            exits: Vec::new(),
            next_site: env.first_site,
            consts: Vec::new(),
            entry: None,
            source_end: 0,
            source: Vec::new(),
            checks: Vec::new(),
            trappable: false,
            block_body: None,
            coverage_store: None,
        }
    }

    fn x64(&self) -> bool {
        self.mode == Mode::X64
    }

    /// Emit through `f`, tagging every resulting instruction with (pc, restore).
    fn op(&mut self, pc: u64, restore: u8, f: impl FnOnce(&mut CodeAssembler)) {
        let before = self.a.instructions().len();
        f(&mut self.a);
        for _ in before..self.a.instructions().len() {
            self.metas.push(Meta { guest_pc: pc, restore, seg: NO_SEG });
        }
    }

    /// A pointer-sized absolute memory operand (disp32; valid in both modes since the context is
    /// below 2 GiB).
    fn word(&self, addr: u64) -> AsmMemoryOperand {
        debug_assert!(addr < 0x8000_0000);
        if self.x64() {
            qword_ptr(addr)
        } else {
            dword_ptr(addr as u32)
        }
    }

    fn slot(&self, slot: usize) -> AsmMemoryOperand {
        self.word(Context::spill_addr(self.env.ctx, slot))
    }

    /// Store an exit reason and leave through the 64-bit exit stub.
    fn emit_exit(a: &mut CodeAssembler, mode: Mode, ctx: u64, exit_stub: u64, value: u64) {
        let r = ctx + OFF_REASON;
        match mode {
            Mode::X64 => {
                a.mov(qword_ptr(r), value as i32).unwrap();
                // Indirect through the context: the cache may be far from the stubs.
                let _ = exit_stub;
                a.jmp(qword_ptr(ctx + OFF_EXIT_PTR)).unwrap();
            }
            Mode::X86 => {
                a.mov(dword_ptr(r as u32), value as i32).unwrap();
                a.mov(dword_ptr(r as u32 + 4), 0).unwrap();
                // jmp far 0x33:exit (EA ptr16:32): back to 64-bit mode for the exit stub.
                let mut b = vec![0xEA];
                b.extend_from_slice(&(exit_stub as u32).to_le_bytes());
                b.extend_from_slice(&0x33u16.to_le_bytes());
                a.db(&b).unwrap();
            }
        }
    }

    /// A patchable rel32 jump (E9, or 0F 8x for a condition) to a new link site.
    fn link(&mut self, pc: u64, target: u64, cc: Option<u8>) {
        let mut at = self.a.create_label();
        let stub = self.a.create_label();
        self.op(pc, 0, |a| {
            a.set_label(&mut at).unwrap();
            match cc {
                None => a.db(&[0xE9, 0, 0, 0, 0]).unwrap(),
                Some(c) => a.db(&[0x0F, 0x80 | c, 0, 0, 0, 0]).unwrap(),
            }
        });
        let id = self.alloc_site();
        self.links.push((at, stub, SiteKind::Link { target }, id));
    }

    fn alloc_site(&mut self) -> usize {
        self.next_site += 1;
        self.next_site - 1
    }

    /// Leave the block through a dispatcher-handled site (embedder exit or far transfer).
    fn site(&mut self, pc: u64, kind: SiteKind) {
        let id = self.alloc_site();
        self.exits.push((kind, id));
        let (mode, ctx, exit_stub) = (self.mode, self.env.ctx, self.env.exit_stub);
        self.op(pc, 0, |a| Self::emit_exit(a, mode, ctx, exit_stub, reason::SITE | ((id as u64) << 8)));
    }

    fn exit_site(&mut self, pc: u64, exit: Exit, resume: u64) {
        self.site(pc, SiteKind::Exit { exit, resume });
    }

    /// Leave before `ins` for the dispatcher to check its accesses against the watched ranges.
    fn mem_watch_site(&mut self, ins: &Instruction) {
        // A block that skips its hook was reported before (it continues a reported block).
        let reported = self.env.policy.block_hook || self.env.skip_block_hook;
        self.site(ins.ip(), SiteKind::MemWatch { ins: *ins, tail: 0, cont: 0, reported });
    }

    /// Before an instruction whose accesses all have addresses LEA computes from the registers
    /// before it (`guard_accesses`): leave through a `MemWatch` site if the first or last page any
    /// of them touches may be watched; otherwise fall through to it. Flags and the scratch
    /// registers are preserved.
    fn mem_guard(&mut self, ins: &Instruction) {
        let pc = ins.ip();
        let x64 = self.x64();
        let ctx = self.env.ctx;
        let (sa, sc, sd, sf) = (self.slot(SPILL_RAX), self.slot(SPILL_RCX), self.slot(SPILL_RDX), self.slot(SPILL_FLAGS));
        let accesses = guard_accesses(ins).expect("a guarded instruction");
        let pages = (ctx + OFF_WATCH_PAGES) as i32;
        let all = ctx + OFF_WATCH_ALL;
        let mut hit = self.a.create_label();
        let mut done = self.a.create_label();
        self.op(pc, 0, |a| {
            if x64 {
                a.mov(sa, rax).unwrap();
                a.mov(sc, rcx).unwrap();
                a.mov(sd, rdx).unwrap();
            } else {
                a.mov(sa, eax).unwrap();
                a.mov(sc, ecx).unwrap();
                a.mov(sd, edx).unwrap();
            }
            for (n, g) in accesses.iter().enumerate() {
                if n > 0 {
                    // The address registers as they were before the instruction.
                    if x64 {
                        a.mov(rax, sa).unwrap();
                        a.mov(rcx, sc).unwrap();
                        a.mov(rdx, sd).unwrap();
                    } else {
                        a.mov(eax, sa).unwrap();
                        a.mov(ecx, sc).unwrap();
                        a.mov(edx, sd).unwrap();
                    }
                }
                let lea = if x64 { Code::Lea_r64_m } else { Code::Lea_r32_m };
                let dst = if x64 { Register::RCX } else { Register::ECX };
                match g.ea {
                    Some(m) => a.add_instruction(Instruction::with2(lea, dst, m).unwrap()).unwrap(),
                    None if x64 => a.mov(rcx, g.absolute).unwrap(),
                    None => a.mov(ecx, g.absolute as u32).unwrap(),
                }
                if n == 0 {
                    if x64 {
                        a.lahf().unwrap();
                        a.seto(al).unwrap();
                        a.mov(sf, rax).unwrap();
                    } else {
                        a.lahf().unwrap();
                        a.seto(al).unwrap();
                        a.mov(sf, eax).unwrap();
                    }
                }
                if x64 {
                    if let Some(off) = g.seg {
                        a.add(rcx, qword_ptr(ctx + off)).unwrap();
                    }
                    if n == 0 {
                        a.cmp(qword_ptr(all), 0).unwrap();
                        a.jne(hit).unwrap();
                    }
                    for last in [false, true] {
                        if last {
                            a.lea(rax, qword_ptr(rcx + g.size - 1)).unwrap();
                        } else {
                            a.mov(rax, rcx).unwrap();
                        }
                        a.shr(rax, 12).unwrap();
                        a.mov(edx, eax).unwrap();
                        a.and(edx, (WATCH_PAGES - 1) as i32).unwrap();
                        a.cmp(qword_ptr(rdx * 8 + pages), rax).unwrap();
                        a.je(hit).unwrap();
                        a.cmp(qword_ptr(rdx * 8 + pages), WATCH_COLLISION as i64 as i32).unwrap();
                        a.je(hit).unwrap();
                    }
                } else {
                    if let Some(off) = g.seg {
                        a.add(ecx, dword_ptr((ctx + off) as u32)).unwrap();
                    }
                    if n == 0 {
                        a.cmp(dword_ptr(all as u32), 0).unwrap();
                        a.jne(hit).unwrap();
                    }
                    for last in [false, true] {
                        if last {
                            a.lea(eax, dword_ptr(ecx + g.size - 1)).unwrap();
                        } else {
                            a.mov(eax, ecx).unwrap();
                        }
                        a.shr(eax, 12).unwrap();
                        a.mov(edx, eax).unwrap();
                        a.and(edx, (WATCH_PAGES - 1) as i32).unwrap();
                        a.cmp(dword_ptr(edx * 8 + pages), eax).unwrap();
                        a.je(hit).unwrap();
                        a.cmp(dword_ptr(edx * 8 + pages), WATCH_COLLISION as u32 as i32).unwrap();
                        a.je(hit).unwrap();
                    }
                }
            }
        });
        let restore = |a: &mut CodeAssembler| {
            if x64 {
                a.mov(rax, sf).unwrap();
                a.add(al, 0x7F).unwrap();
                a.sahf().unwrap();
                a.mov(rax, sa).unwrap();
                a.mov(rcx, sc).unwrap();
                a.mov(rdx, sd).unwrap();
            } else {
                a.mov(eax, sf).unwrap();
                a.add(al, 0x7F).unwrap();
                a.sahf().unwrap();
                a.mov(eax, sa).unwrap();
                a.mov(ecx, sc).unwrap();
                a.mov(edx, sd).unwrap();
            }
        };
        self.op(pc, 0, |a| {
            restore(a);
            a.jmp(done).unwrap();
            a.set_label(&mut hit).unwrap();
            restore(a);
        });
        self.mem_watch_site(ins);
        self.op(pc, 0, |a| {
            a.set_label(&mut done).unwrap();
            a.zero_bytes().unwrap();
        });
    }

    /// The basic-block hook exit; the block's body follows it (size and count filled in by `finish`).
    fn block_hook(&mut self, pc: u64) {
        self.site(pc, SiteKind::BlockHook { pc, size: 0, insns: 0, body: 0 });
        let mut body = self.a.create_label();
        self.op(pc, 0, |a| {
            a.set_label(&mut body).unwrap();
            a.zero_bytes().unwrap();
        });
        self.block_body = Some(body);
    }

    fn constant(&mut self, value: u64) -> CodeLabel {
        let l = self.a.create_label();
        self.consts.push((l, value));
        l
    }

    fn spill2(&mut self, pc: u64) {
        let (sa, sc) = (self.slot(SPILL_RAX), self.slot(SPILL_RCX));
        let x64 = self.x64();
        self.op(pc, 0, |a| {
            if x64 {
                a.mov(sa, rax).unwrap();
                a.mov(sc, rcx).unwrap();
            } else {
                a.mov(sa, eax).unwrap();
                a.mov(sc, ecx).unwrap();
            }
        });
    }

    /// Indirect branch to the guest target in (R/E)CX, with RAX/RCX spilled: jump through the
    /// table entry for the low 16 bits of the target. Every entry points at the IBL prologue of
    /// some block (which checks that it is the right one) or at the miss stub. Flags-free.
    fn ibl_tail(&mut self, pc: u64) {
        if self.env.policy.single_step || self.env.step {
            // Always take the miss path: the dispatcher must see every instruction.
            let (mode, ctx, exit_stub) = (self.mode, self.env.ctx, self.env.exit_stub);
            let (sa, sc) = (self.slot(SPILL_RAX), self.slot(SPILL_RCX));
            let target = self.word(ctx + OFF_IBL_TARGET);
            self.op(pc, R_AC, |a| {
                if mode == Mode::X64 {
                    a.mov(target, rcx).unwrap();
                    a.mov(rax, sa).unwrap();
                    a.mov(rcx, sc).unwrap();
                } else {
                    a.mov(target, ecx).unwrap();
                    a.mov(dword_ptr((ctx + OFF_IBL_TARGET) as u32 + 4), 0).unwrap();
                    a.mov(eax, sa).unwrap();
                    a.mov(ecx, sc).unwrap();
                }
                Self::emit_exit(a, mode, ctx, exit_stub, reason::IBL_MISS);
            });
            return;
        }
        let table = self.env.ibl_table as i32;
        let x64 = self.x64();
        self.op(pc, R_AC, |a| {
            a.movzx(eax, cx).unwrap();
            if x64 {
                a.jmp(qword_ptr(rax * 8 + table)).unwrap();
            } else {
                a.jmp(dword_ptr(eax * 8 + table)).unwrap();
            }
        });
    }

    /// The IBL prologue at the start of every block (target in RCX, RAX/RCX spilled): continue
    /// into the block if the target is this block's guest PC, else leave as an IBL miss.
    fn ibl_entry(&mut self, pc: u64) -> CodeLabel {
        let (sa, sc) = (self.slot(SPILL_RAX), self.slot(SPILL_RCX));
        let ibl_target = self.word(self.env.ctx + OFF_IBL_TARGET);
        let (mode, ctx, exit_stub) = (self.mode, self.env.ctx, self.env.exit_stub);
        let mut entry = self.a.create_label();
        self.op(0, 0, |a| {
            let mut ok = a.create_label();
            if mode == Mode::X64 && pc < 0x8000_0000 {
                // Low guest code: the PC fits a disp32.
                a.lea(rcx, qword_ptr(rcx - pc as i32)).unwrap();
                a.jrcxz(ok).unwrap();
                a.lea(rcx, qword_ptr(rcx + pc as i32)).unwrap();
                a.mov(ibl_target, rcx).unwrap();
                a.mov(rax, sa).unwrap();
                a.mov(rcx, sc).unwrap();
            } else if mode == Mode::X64 {
                a.mov(rax, pc.wrapping_neg()).unwrap();
                a.lea(rcx, qword_ptr(rcx + rax)).unwrap();
                a.jrcxz(ok).unwrap();
                a.mov(rax, pc).unwrap();
                a.lea(rcx, qword_ptr(rcx + rax)).unwrap();
                a.mov(ibl_target, rcx).unwrap();
                a.mov(rax, sa).unwrap();
                a.mov(rcx, sc).unwrap();
            } else {
                a.lea(ecx, dword_ptr(ecx - pc as u32 as i32)).unwrap();
                a.jecxz(ok).unwrap();
                a.lea(ecx, dword_ptr(ecx + pc as u32 as i32)).unwrap();
                a.mov(ibl_target, ecx).unwrap();
                a.mov(dword_ptr((ctx + OFF_IBL_TARGET) as u32 + 4), 0).unwrap();
                a.mov(eax, sa).unwrap();
                a.mov(ecx, sc).unwrap();
            }
            Self::emit_exit(a, mode, ctx, exit_stub, reason::IBL_MISS);
            a.set_label(&mut ok).unwrap();
            if mode == Mode::X64 {
                a.mov(rax, sa).unwrap();
                a.mov(rcx, sc).unwrap();
            } else {
                a.mov(eax, sa).unwrap();
                a.mov(ecx, sc).unwrap();
            }
            a.set_label(&mut entry).unwrap();
            a.zero_bytes().unwrap();
        });
        entry
    }

    /// `mov (r/e)cx, <op0>` for indirect jmp/call targets. A faulting load leaves RCX unmodified, so
    /// the recovery mask is empty.
    fn load_target(&mut self, ins: &Instruction) -> Result<(), &'static str> {
        let pc = ins.ip();
        let (code, dst, sizes): (Code, Register, &[MemorySize]) = if self.x64() {
            (Code::Mov_r64_rm64, Register::RCX, &[MemorySize::UInt64, MemorySize::QwordOffset])
        } else {
            (Code::Mov_r32_rm32, Register::ECX, &[MemorySize::UInt32, MemorySize::DwordOffset])
        };
        let i = match ins.op0_kind() {
            OpKind::Register => Instruction::with2(code, dst, ins.op0_register()).map_err(|_| "indirect branch register")?,
            OpKind::Memory if matches!(seg_of(ins), Register::FS | Register::GS) => {
                if !sizes.contains(&ins.memory_size()) {
                    return Err("indirect branch with an unusual operand size");
                }
                // lea cx, [offset] ; mov ax, [ctx.seg_base] ; lea cx, [cx + ax] ; mov cx, [cx]
                // RAX/RCX are spilled already.
                let addr_size = if ins.memory_base() != Register::None {
                    ins.memory_base().size()
                } else if ins.memory_index() != Register::None {
                    ins.memory_index().size()
                } else {
                    self.mode.bitness() as usize / 8
                };
                let lea32 = !self.x64() || addr_size == 4;
                let lea_code = if lea32 { Code::Lea_r32_m } else { Code::Lea_r64_m };
                let lea_dst = if lea32 { Register::ECX } else { Register::RCX };
                let m = MemoryOperand::new(
                    ins.memory_base(),
                    ins.memory_index(),
                    ins.memory_index_scale(),
                    ins.memory_displacement64() as i64,
                    if ins.memory_base() == Register::None { if lea32 { 4 } else { 8 } } else { ins.memory_displ_size() },
                    false,
                    Register::None,
                );
                let lea = Instruction::with2(lea_code, lea_dst, m).map_err(|_| "indirect branch lea")?;
                let segbase = self.word(self.env.ctx + if seg_of(ins) == Register::FS { OFF_FS_BASE } else { OFF_GS_BASE });
                let x64 = self.x64();
                self.op(pc, 0, |a| a.add_instruction(lea).unwrap());
                self.op(pc, R_AC, |a| {
                    if x64 {
                        a.mov(rax, segbase).unwrap();
                        a.lea(rcx, qword_ptr(rcx + rax)).unwrap();
                        a.mov(rcx, qword_ptr(rcx)).unwrap();
                    } else {
                        a.mov(eax, segbase).unwrap();
                        a.lea(ecx, dword_ptr(ecx + eax)).unwrap();
                        a.mov(ecx, dword_ptr(ecx)).unwrap();
                    }
                });
                return Ok(());
            }
            OpKind::Memory => {
                if !sizes.contains(&ins.memory_size()) {
                    return Err("indirect branch with an unusual operand size");
                }
                let displ_size = if ins.memory_base() == Register::RIP {
                    8
                } else if ins.memory_displ_size() == 0 && ins.memory_base() == Register::None {
                    4
                } else {
                    ins.memory_displ_size()
                };
                let m = MemoryOperand::new(
                    ins.memory_base(),
                    ins.memory_index(),
                    ins.memory_index_scale(),
                    ins.memory_displacement64() as i64,
                    displ_size,
                    false,
                    ins.segment_prefix(),
                );
                Instruction::with2(code, dst, m).map_err(|_| "indirect branch memory")?
            }
            _ => return Err("indirect branch operand"),
        };
        self.op(pc, 0, |a| a.add_instruction(i).unwrap());
        Ok(())
    }

    /// `mov r/m, sreg` and `push sreg` with the guest's selector value as a constant.
    fn sreg_read(&mut self, ins: &Instruction, value: u16) -> Result<(), &'static str> {
        let pc = ins.ip();
        let v = i32::from(value);
        if ins.mnemonic() == Mnemonic::Push {
            if !matches!(ins.code(), Code::Pushq_FS | Code::Pushq_GS | Code::Pushd_ES | Code::Pushd_CS | Code::Pushd_SS | Code::Pushd_DS | Code::Pushd_FS | Code::Pushd_GS) {
                return Err("16-bit segment register push");
            }
            self.op(pc, 0, |a| a.push(v).unwrap()); // push imm32: 8 bytes in x64, 4 in x86
            return Ok(());
        }
        match ins.op0_kind() {
            OpKind::Register => {
                let r = ins.op0_register();
                let i = match r.size() {
                    2 => Instruction::with2(Code::Mov_r16_imm16, r, u32::from(value)),
                    4 => Instruction::with2(Code::Mov_r32_imm32, r, u32::from(value)),
                    // `mov r64, sreg` zero-extends: write the 32-bit register.
                    8 => Instruction::with2(Code::Mov_r32_imm32, r.full_register32(), u32::from(value)),
                    _ => return Err("segment register read size"),
                }
                .map_err(|_| "segment register read")?;
                self.op(pc, 0, |a| a.add_instruction(i).unwrap());
            }
            OpKind::Memory => {
                if matches!(seg_of(ins), Register::FS | Register::GS) {
                    return Err("segment register store through fs:/gs:");
                }
                let m = MemoryOperand::new(
                    ins.memory_base(),
                    ins.memory_index(),
                    ins.memory_index_scale(),
                    ins.memory_displacement64() as i64,
                    if ins.memory_base() == Register::RIP { 8 } else if ins.memory_base() == Register::None { self.mode.bitness() / 8 } else { ins.memory_displ_size() },
                    false,
                    Register::None,
                );
                let i = Instruction::with2(Code::Mov_rm16_imm16, m, u32::from(value)).map_err(|_| "segment register store")?;
                self.op(pc, 0, |a| a.add_instruction(i).unwrap());
            }
            _ => return Err("segment register read operand"),
        }
        Ok(())
    }

    /// One iteration of a REP string instruction (single-step mode), flags-free:
    ///   jcxz done ; <op without REP> ; lea cx, [cx-1] ; (repe/repne: jz/jnz-out to done) ;
    ///   jcxz done ; -> link to this instruction (more iterations) ; done: -> link to next
    fn rep_step(&mut self, ins: &Instruction) {
        let pc = ins.ip();
        let next = ins.next_ip();
        let mut one = unanchored(ins);
        one.set_has_rep_prefix(false);
        one.set_has_repe_prefix(false);
        one.set_has_repne_prefix(false);
        // The counter follows the address size: RCX, ECX, or CX (16-bit addressing in x86 code,
        // which keeps ECX[31:16]).
        let uses32 = (0..ins.op_count()).any(|i| matches!(ins.op_kind(i), OpKind::MemoryESEDI | OpKind::MemorySegESI | OpKind::MemorySegEDI));
        let uses16 = (0..ins.op_count()).any(|i| matches!(ins.op_kind(i), OpKind::MemoryESDI | OpKind::MemorySegSI | OpKind::MemorySegDI));
        let addr64 = self.mode == Mode::X64 && !uses32;
        let repe = ins.has_repe_prefix() && matches!(ins.mnemonic(), Mnemonic::Cmpsb | Mnemonic::Cmpsw | Mnemonic::Cmpsd | Mnemonic::Cmpsq | Mnemonic::Scasb | Mnemonic::Scasw | Mnemonic::Scasd | Mnemonic::Scasq);
        let repne = ins.has_repne_prefix();
        let x64 = self.mode == Mode::X64;
        let mut done = self.a.create_label();
        let jz = |a: &mut CodeAssembler| {
            if addr64 {
                a.jrcxz(done).unwrap();
            } else if uses16 {
                // a16 o32: iced's jcxz is o16, which would truncate EIP.
                a.add_instruction(Instruction::with_branch(Code::Jcxz_rel8_32, label_id(done)).unwrap()).unwrap();
            } else if x64 {
                // a32 in 64-bit code: iced's jecxz is the 16/32-bit form.
                a.add_instruction(Instruction::with_branch(Code::Jecxz_rel8_64, label_id(done)).unwrap()).unwrap();
            } else {
                a.jecxz(done).unwrap();
            }
        };
        self.op(pc, 0, |a| {
            jz(a);
            a.add_instruction(one).unwrap();
            if addr64 {
                a.lea(rcx, qword_ptr(rcx - 1)).unwrap();
            } else if uses16 {
                a.lea(cx, ptr(ecx - 1)).unwrap();
            } else {
                a.lea(ecx, dword_ptr(ecx - 1)).unwrap();
            }
            if repe {
                a.jne(done).unwrap(); // repe stops when ZF = 0
            } else if repne {
                a.je(done).unwrap(); // repne stops when ZF = 1
            }
            jz(a);
        });
        self.link(pc, pc, None); // iterations remain: step again at the same instruction
        self.op(pc, 0, |a| {
            a.set_label(&mut done).unwrap();
            a.zero_bytes().unwrap();
        });
        self.link(pc, next, None);
    }

    /// Compare the guest bytes at `from` with `expect` (flags-free; RAX/RCX spilled and restored on
    /// the success path); jump to `fail` (RAX/RCX still spilled) on a difference. 8-byte chunks in
    /// x64, 4-byte in x86, exact-width tails: nothing past the block's source is read.
    fn emit_source_check(&mut self, pc: u64, from: u64, expect: &[u8], fail: CodeLabel) {
        let (sa, sc) = (self.slot(SPILL_RAX), self.slot(SPILL_RCX));
        let x64 = self.x64();
        let mut off = 0usize;
        let mut chunks = Vec::new();
        while off < expect.len() {
            let left = expect.len() - off;
            let w = if x64 && left >= 8 { 8 } else if left >= 4 { 4 } else if left >= 2 { 2 } else { 1 };
            let mut v = [0u8; 8];
            v[..w].copy_from_slice(&expect[off..off + w]);
            chunks.push((from + off as u64, w, u64::from_le_bytes(v)));
            off += w;
        }
        self.op(pc, 1 << SPILL_RAX | 1 << SPILL_RCX, |a| {
            if x64 {
                a.mov(sa, rax).unwrap();
                a.mov(sc, rcx).unwrap();
            } else {
                a.mov(sa, eax).unwrap();
                a.mov(sc, ecx).unwrap();
            }
            for (addr, w, v) in chunks {
                let mut ok = a.create_label();
                if x64 {
                    // rcx = the guest bytes (zero-extended for narrow chunks).
                    let low = addr < 0x8000_0000;
                    if !low {
                        a.mov(rcx, addr).unwrap();
                    }
                    let m = |sz: u8| -> AsmMemoryOperand {
                        match (sz, low) {
                            (8, true) => qword_ptr(addr),
                            (4, true) => dword_ptr(addr),
                            (2, true) => word_ptr(addr),
                            (_, true) => byte_ptr(addr),
                            (8, false) => qword_ptr(rcx),
                            (4, false) => dword_ptr(rcx),
                            (2, false) => word_ptr(rcx),
                            (_, false) => byte_ptr(rcx),
                        }
                    };
                    match w {
                        8 => {
                            a.mov(rcx, m(8)).unwrap();
                            a.mov(rax, v.wrapping_neg()).unwrap();
                            a.lea(rcx, qword_ptr(rcx + rax)).unwrap();
                        }
                        4 => {
                            // Adding the wrapped negation: subtracting 0x8000_0000 would need a
                            // displacement of 2^31. The 32-bit LEA wraps either way.
                            a.mov(ecx, m(4)).unwrap();
                            a.lea(ecx, ptr(rcx + (v as u32).wrapping_neg() as i32)).unwrap();
                        }
                        2 => {
                            a.movzx(ecx, m(2)).unwrap();
                            a.lea(ecx, ptr(rcx - v as i32)).unwrap();
                        }
                        _ => {
                            a.movzx(ecx, m(1)).unwrap();
                            a.lea(ecx, ptr(rcx - v as i32)).unwrap();
                        }
                    }
                    a.jrcxz(ok).unwrap();
                } else {
                    let a32 = addr as u32;
                    match w {
                        4 => a.mov(ecx, dword_ptr(a32)).unwrap(),
                        2 => a.movzx(ecx, word_ptr(a32)).unwrap(),
                        _ => a.movzx(ecx, byte_ptr(a32)).unwrap(),
                    }
                    a.lea(ecx, ptr(ecx + (v as u32).wrapping_neg() as i32)).unwrap();
                    a.jecxz(ok).unwrap();
                }
                a.jmp(fail).unwrap();
                a.set_label(&mut ok).unwrap();
                a.zero_bytes().unwrap();
            }
            if x64 {
                a.mov(rax, sa).unwrap();
                a.mov(rcx, sc).unwrap();
            } else {
                a.mov(eax, sa).unwrap();
                a.mov(ecx, sc).unwrap();
            }
        });
    }

    /// `rd/wr{fs,gs}base`: the guest's segment bases live in the context, not in the host's registers. The 32-bit
    /// forms read the low half and write a zero-extended value, like the hardware.
    fn segment_base_access(&mut self, pc: u64, ins: &Instruction) {
        let is_fs = matches!(ins.mnemonic(), Mnemonic::Rdfsbase | Mnemonic::Wrfsbase);
        let write = matches!(ins.mnemonic(), Mnemonic::Wrfsbase | Mnemonic::Wrgsbase);
        let slot = self.env.ctx + if is_fs { OFF_FS_BASE } else { OFF_GS_BASE };
        let reg = ins.op0_register();
        let wide = reg.is_gpr64();
        let index = reg.full_register().number() - Register::RAX.number();
        self.op(pc, 0, |a| {
            if wide {
                let r = crate::stubs::gpr64(index);
                if write {
                    a.mov(qword_ptr(slot), r).unwrap();
                } else {
                    a.mov(r, qword_ptr(slot)).unwrap();
                }
            } else {
                let r = gpr32(index);
                if write {
                    a.mov(dword_ptr(slot), r).unwrap();
                    a.mov(dword_ptr(slot + 4), 0).unwrap();
                } else {
                    a.mov(r, dword_ptr(slot)).unwrap();
                }
            }
        });
    }

    /// Checked code: jump to a stub (emitted in `finish`, once the block's extent is known) that
    /// compares the guest bytes `[from, source_end)` with the snapshot, and continue here.
    fn check_point(&mut self, pc: u64, from: u64) {
        let stub = self.a.create_label();
        let mut resume = self.a.create_label();
        self.op(pc, 0, |a| {
            a.jmp(stub).unwrap();
            a.set_label(&mut resume).unwrap();
            a.zero_bytes().unwrap();
        });
        self.checks.push((stub, resume, from, from, pc == from));
    }

    /// Like `op`, but a fault also restores GPR `seg` from SPILL_SEG.
    fn op_seg(&mut self, pc: u64, seg: u8, f: impl FnOnce(&mut CodeAssembler)) {
        let before = self.metas.len();
        self.op(pc, 0, f);
        for m in &mut self.metas[before..] {
            m.seg = seg;
        }
    }

    /// Rewrite an instruction whose explicit memory operand uses FS or GS: the guest segment base
    /// comes from the context, and the host's own FS/GS are never used (ARCHITECTURE §6).
    ///   mov [SPILL_SEG], S ; mov S, [ctx.fs/gs_base] ; (lea S, [S + base]) ;
    ///   <ins with [S + index*scale + disp], no segment prefix> ; mov S, [SPILL_SEG]
    /// S is a GPR the instruction doesn't use. All of it is flags-free.
    fn seg_rewrite(&mut self, ins: &Instruction) -> Result<(), &'static str> {
        let pc = ins.ip();
        let base = ins.memory_base();
        if base == Register::RIP || base == Register::EIP {
            return Err("fs:/gs: with a RIP-relative operand");
        }
        let addr_size = if base != Register::None {
            base.size()
        } else if ins.memory_index() != Register::None {
            ins.memory_index().size()
        } else {
            self.mode.bitness() as usize / 8
        };
        let x64 = self.x64();
        let addr_override_32 = x64 && addr_size == 4;
        if !addr_override_32 && addr_size * 8 != self.mode.bitness() as usize {
            return Err("fs:/gs: with an address-size override");
        }
        let seg_off = if seg_of(ins) == Register::FS { OFF_FS_BASE } else { OFF_GS_BASE };
        let s = scratch_for(ins, self.mode).ok_or("no free scratch register")?;
        let base_idx = (base != Register::None).then(|| base.full_register().number());
        let (spill, segbase) = (self.slot(SPILL_SEG), self.word(self.env.ctx + seg_off));
        let mut m = unanchored(ins);
        // The moffs forms (mov al/ax/eax/rax <-> [abs]) can't take a base: use the ModRM forms,
        // which have the same operand order.
        let modrm = match m.code() {
            Code::Mov_AL_moffs8 => Some(Code::Mov_r8_rm8),
            Code::Mov_AX_moffs16 => Some(Code::Mov_r16_rm16),
            Code::Mov_EAX_moffs32 => Some(Code::Mov_r32_rm32),
            Code::Mov_RAX_moffs64 => Some(Code::Mov_r64_rm64),
            Code::Mov_moffs8_AL => Some(Code::Mov_rm8_r8),
            Code::Mov_moffs16_AX => Some(Code::Mov_rm16_r16),
            Code::Mov_moffs32_EAX => Some(Code::Mov_rm32_r32),
            Code::Mov_moffs64_RAX => Some(Code::Mov_rm64_r64),
            _ => None,
        };
        if let Some(c) = modrm {
            m.set_code(c);
        }
        // `pop m` computes its address after incrementing RSP; S was built from the old RSP.
        let mut disp = ins.memory_displacement64();
        if ins.mnemonic() == Mnemonic::Pop && matches!(base, Register::RSP | Register::ESP) {
            disp = disp.wrapping_add(ins.memory_size().size() as u64);
            if !x64 || addr_override_32 {
                disp &= 0xFFFF_FFFF;
            }
        }
        let seg = s as u8;
        if addr_override_32 {
            // 64-bit code with 0x67 address-size override (e.g. `mov rax, qword ptr gs:[eax]`):
            // compute the 32-bit effective offset with a 32-bit LEA (wraps mod 2^32 and
            // zero-extends to 64 bits, flags-free), then add the 64-bit segment base using a
            // short-lived temporary restored before the guest memory access so fault recovery
            // only needs `SPILL_SEG`.
            let disp32 = disp as u32;
            let lea_displ_size = if base == Register::None {
                4
            } else if disp32 == 0 && !matches!(base, Register::EBP | Register::R13D) {
                0
            } else if i8::try_from(disp32 as i32).is_ok() {
                1
            } else {
                4
            };
            let ea = MemoryOperand::new(
                base,
                ins.memory_index(),
                ins.memory_index_scale(),
                disp32 as i32 as i64,
                lea_displ_size,
                false,
                Register::None,
            );
            let lea = Instruction::with2(Code::Lea_r32_m, GPR32_ALL[s], ea).map_err(|_| "fs:/gs: 32-bit address-size lea")?;
            let t = if s != 0 { 0 } else { 1 };
            let spill_tmp = self.slot(SPILL_TMP);
            m.set_memory_base(GPR64[s]);
            m.set_memory_index(Register::None);
            m.set_memory_index_scale(1);
            m.set_memory_displacement64(0);
            m.set_memory_displ_size(if matches!(GPR64[s], Register::RBP | Register::R13) { 1 } else { 0 });
            m.set_segment_prefix(Register::None);
            self.op(pc, 0, |a| a.mov(spill, ASM64[s]).unwrap());
            self.op_seg(pc, seg, |a| {
                a.add_instruction(lea).unwrap();
                a.mov(spill_tmp, ASM64[t]).unwrap();
                a.mov(ASM64[t], segbase).unwrap();
                a.lea(ASM64[s], qword_ptr(ASM64[s] + ASM64[t])).unwrap();
                a.mov(ASM64[t], spill_tmp).unwrap();
            });
            self.op_seg(pc, seg, |a| a.add_instruction(m).unwrap());
            self.op(pc, 0, |a| a.mov(ASM64[s], spill).unwrap());
            return Ok(());
        }
        m.set_memory_base(if x64 { GPR64[s] } else { GPR32[s] });
        m.set_segment_prefix(Register::None);
        m.set_memory_displacement64(disp);
        // An explicit 32-bit displacement keeps the encoder from needing the original form.
        m.set_memory_displ_size(if x64 { 8 } else { 4 });
        self.op(pc, 0, |a| if x64 { a.mov(spill, ASM64[s]).unwrap() } else { a.mov(spill, ASM32[s]).unwrap() });
        self.op_seg(pc, seg, |a| {
            if x64 {
                a.mov(ASM64[s], segbase).unwrap();
                if let Some(b) = base_idx {
                    a.lea(ASM64[s], qword_ptr(ASM64[b] + ASM64[s])).unwrap(); // base first: RSP cannot be an index
                }
            } else {
                a.mov(ASM32[s], segbase).unwrap();
                if let Some(b) = base_idx {
                    a.lea(ASM32[s], dword_ptr(ASM32[b] + ASM32[s])).unwrap(); // base first: ESP cannot be an index
                }
            }
        });
        self.op_seg(pc, seg, |a| a.add_instruction(m).unwrap());
        self.op(pc, 0, |a| if x64 { a.mov(ASM64[s], spill).unwrap() } else { a.mov(ASM32[s], spill).unwrap() });
        Ok(())
    }

    /// Block-entry stop poll and budget charge (flags-free). The charge `N` is a marker patched in
    /// `finish` once the block's instruction count is known:
    ///   spill rcx ; rcx = [stop] ; jrcxz go ; -> STOP site
    ///   go: ecx = [remaining] - N ; [remaining] = ecx ; ecx = sign byte ; jrcxz ok ;
    ///       [remaining] += N ; -> BUDGET site
    ///   ok: reload rcx
    fn entry_check(&mut self, pc: u64) {
        let x64 = self.x64();
        let ctx = self.env.ctx;
        let spill = self.slot(SPILL_RCX);
        let stop = self.word(ctx + OFF_STOP);
        let rem = (ctx + OFF_REMAINING) as u32;
        let stop_id = self.alloc_site();
        self.exits.push((SiteKind::Stop { pc }, stop_id));
        let budget_id = self.alloc_site();
        self.exits.push((SiteKind::Budget { pc, n: 0 }, budget_id)); // n filled in by the vCPU
        let (mode, exit_stub) = (self.mode, self.env.exit_stub);
        self.op(pc, 0, |a| if x64 { a.mov(spill, rcx).unwrap() } else { a.mov(spill, ecx).unwrap() });
        self.op(pc, R_RCX, |a| {
            let mut go = a.create_label();
            let mut ok = a.create_label();
            if x64 {
                a.mov(rcx, stop).unwrap();
                a.jrcxz(go).unwrap();
                a.mov(rcx, spill).unwrap();
            } else {
                a.mov(ecx, stop).unwrap();
                a.jecxz(go).unwrap();
                a.mov(ecx, spill).unwrap();
            }
            Self::emit_exit(a, mode, ctx, exit_stub, reason::SITE | ((stop_id as u64) << 8));
            a.set_label(&mut go).unwrap();
            a.mov(ecx, dword_ptr(rem)).unwrap();
            if x64 {
                a.lea(ecx, ptr(rcx + SUB_MARK)).unwrap();
            } else {
                a.lea(ecx, ptr(ecx + SUB_MARK)).unwrap();
            }
            a.mov(dword_ptr(rem), ecx).unwrap();
            a.movzx(ecx, byte_ptr(rem + 3)).unwrap();
            if x64 {
                a.jrcxz(ok).unwrap();
            } else {
                a.jecxz(ok).unwrap();
            }
            a.mov(ecx, dword_ptr(rem)).unwrap();
            if x64 {
                a.lea(ecx, ptr(rcx + ADD_MARK)).unwrap();
                a.mov(dword_ptr(rem), ecx).unwrap();
                a.mov(rcx, spill).unwrap();
            } else {
                a.lea(ecx, ptr(ecx + ADD_MARK)).unwrap();
                a.mov(dword_ptr(rem), ecx).unwrap();
                a.mov(ecx, spill).unwrap();
            }
            Self::emit_exit(a, mode, ctx, exit_stub, reason::SITE | ((budget_id as u64) << 8));
            a.set_label(&mut ok).unwrap();
            if x64 {
                a.mov(rcx, spill).unwrap();
            } else {
                a.mov(ecx, spill).unwrap();
            }
        });
    }

    /// Push the guest return address (from a constant next to the block). Flags-free.
    fn push_return(&mut self, pc: u64, next: u64, restore: u8) {
        if self.x64() {
            // `push imm32` would sign-extend, so 64-bit return addresses come from a constant.
            let ret = self.constant(next);
            self.op(pc, restore, |a| a.push(qword_ptr(ret)).unwrap());
        } else {
            self.op(pc, restore, |a| a.push(next as u32 as i32).unwrap());
        }
    }

    /// Record an AFL-style edge transition `(prev_loc ^ cur_loc)` into the fixed edge bitmap
    /// with branchless saturation at 255, preserving all GPRs and RFLAGS.
    fn emit_edge_coverage(&mut self, pc: u64, map_base: u64, cur_loc: u32) {
        let x64 = self.x64();
        let (sa, sc, sf) = (self.slot(SPILL_RAX), self.slot(SPILL_RCX), self.slot(SPILL_FLAGS));
        let prev_loc = dword_ptr((self.env.ctx + OFF_PREV_LOC) as u32);
        let map = map_base as i32;
        let next_prev = (cur_loc >> 1) as i32;
        self.op(pc, 0, |a| {
            if x64 {
                a.mov(sa, rax).unwrap();
                a.mov(sc, rcx).unwrap();
                a.lahf().unwrap();
                a.seto(al).unwrap();
                a.mov(sf, rax).unwrap();
                a.mov(ecx, prev_loc).unwrap();
                a.xor(ecx, cur_loc as i32).unwrap();
                a.movzx(eax, byte_ptr(rcx + map)).unwrap();
                a.add(al, 1).unwrap();
                a.sbb(al, 0).unwrap();
                a.mov(byte_ptr(rcx + map), al).unwrap();
                a.mov(prev_loc, next_prev).unwrap();
                a.mov(rax, sf).unwrap();
                a.add(al, 0x7F).unwrap();
                a.sahf().unwrap();
                a.mov(rcx, sc).unwrap();
                a.mov(rax, sa).unwrap();
            } else {
                a.mov(sa, eax).unwrap();
                a.mov(sc, ecx).unwrap();
                a.lahf().unwrap();
                a.seto(al).unwrap();
                a.mov(sf, eax).unwrap();
                a.mov(ecx, prev_loc).unwrap();
                a.xor(ecx, cur_loc as i32).unwrap();
                a.movzx(eax, byte_ptr(ecx + map)).unwrap();
                a.add(al, 1).unwrap();
                a.sbb(al, 0).unwrap();
                a.mov(byte_ptr(ecx + map), al).unwrap();
                a.mov(prev_loc, next_prev).unwrap();
                a.mov(eax, sf).unwrap();
                a.add(al, 0x7F).unwrap();
                a.sahf().unwrap();
                a.mov(ecx, sc).unwrap();
                a.mov(eax, sa).unwrap();
            }
        });
    }
}

const GPR64: [Register; 16] = [
    Register::RAX,
    Register::RCX,
    Register::RDX,
    Register::RBX,
    Register::RSP,
    Register::RBP,
    Register::RSI,
    Register::RDI,
    Register::R8,
    Register::R9,
    Register::R10,
    Register::R11,
    Register::R12,
    Register::R13,
    Register::R14,
    Register::R15,
];
const GPR32: [Register; 8] = [Register::EAX, Register::ECX, Register::EDX, Register::EBX, Register::ESP, Register::EBP, Register::ESI, Register::EDI];
const GPR32_ALL: [Register; 16] = [
    Register::EAX,
    Register::ECX,
    Register::EDX,
    Register::EBX,
    Register::ESP,
    Register::EBP,
    Register::ESI,
    Register::EDI,
    Register::R8D,
    Register::R9D,
    Register::R10D,
    Register::R11D,
    Register::R12D,
    Register::R13D,
    Register::R14D,
    Register::R15D,
];
const ASM64: [AsmRegister64; 16] = [rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15];
const ASM32: [AsmRegister32; 8] = [eax, ecx, edx, ebx, esp, ebp, esi, edi];

/// A guest instruction to hand to the assembler, without its guest IP. The block encoder treats an
/// IP-relative target that equals the IP of an instruction in the same block as a reference to that
/// instruction and moves it along to the instruction's new address: a guest `lea r, [rip+d]` naming
/// one of the block's own instructions would then yield a code cache address. The target itself is
/// kept: for an IP-relative operand the decoder stores the absolute address.
fn unanchored(ins: &Instruction) -> Instruction {
    let mut i = *ins;
    i.set_ip(0);
    i
}

/// The effective segment of an instruction's memory operand.
fn seg_of(ins: &Instruction) -> Register {
    if ins.segment_prefix() != Register::None {
        ins.segment_prefix()
    } else {
        ins.memory_segment()
    }
}

/// Whether the instruction has an explicit memory operand through FS or GS that must be rewritten.
fn needs_seg_rewrite(ins: &Instruction) -> bool {
    (0..ins.op_count()).any(|i| ins.op_kind(i) == OpKind::Memory)
        && matches!(seg_of(ins), Register::FS | Register::GS)
        && !matches!(ins.mnemonic(), Mnemonic::Lea | Mnemonic::Nop)
}

/// How a memory watch treats an instruction (see `Policy::mem_watch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemClass {
    /// No data access (including `lea`, prefetches and cache maintenance).
    None,
    /// One explicit memory operand of a static size, in a non-branching instruction: an inline
    /// check of the pages it touches decides whether it leaves through a `MemWatch` site.
    Guarded,
    /// Any other data access: the instruction always leaves through a `MemWatch` site, and the
    /// dispatcher checks its accesses exactly.
    Exit,
}

/// Instructions with data accesses a memory watch can't follow (their footprint depends on state
/// it doesn't model), and that a supported host doesn't run in user mode anyway.
pub fn mem_watch_exclusion(ins: &Instruction) -> Option<&'static str> {
    use Mnemonic::*;
    match ins.mnemonic() {
        // VIA PadLock / Zhaoxin: #UD on Intel and AMD.
        Xstore | Xstore_alt | Xcryptecb | Xcryptcbc | Xcryptctr | Xcryptcfb | Xcryptofb | Xsha1 | Xsha256 | Xsha512 | Xsha512_alt | Montmul
        | Ccs_hash | Ccs_encrypt => Some("memory watch: VIA/Zhaoxin instruction"),
        // AMD LWP (removed from current CPUs), and CPL 0 only.
        Llwpcb | Rdmsrlist | Wrmsrlist | Pbndkb => Some("memory watch: privileged or obsolete instruction"),
        // AMX: rows and stride come from the tile configuration.
        Tileloadd | Tileloaddt1 | Tilestored => Some("memory watch: AMX tile load/store"),
        _ => None,
    }
}

/// The branch target a `CodeAssembler` label stands for in an `Instruction` (iced keeps it
/// private; its `Debug` output carries it). Checked against iced's own label branches in a test.
fn label_id(label: CodeLabel) -> u64 {
    let text = format!("{label:?}");
    let digits = text.split("id: ").nth(1).and_then(|t| t.split(|c: char| !c.is_ascii_digit()).next());
    digits.and_then(|d| d.parse().ok()).expect("iced CodeLabel debug format")
}

#[cfg(test)]
#[test]
fn label_id_matches_iced_label_branches() {
    let mut a = CodeAssembler::new(32).unwrap();
    let _ = a.create_label();
    let mut l = a.create_label();
    a.jcxz(l).unwrap();
    a.add_instruction(Instruction::with_branch(Code::Jcxz_rel8_32, label_id(l)).unwrap()).unwrap();
    a.set_label(&mut l).unwrap();
    a.nop().unwrap();
    let ins = a.instructions();
    assert_eq!(ins[0].near_branch_target(), ins[1].near_branch_target());
    // iced's jcxz is o16 (66 67 E3: a taken branch truncates EIP); ours is a16 o32 (67 E3), and
    // both resolved to the label.
    let bytes = a.assemble(0x1000).unwrap();
    assert_eq!(bytes, [0x66, 0x67, 0xE3, 0x03, 0x67, 0xE3, 0x00, 0x90]);
}

#[cfg(test)]
#[test]
fn guard_of_16_bit_addressing_keeps_a_16_bit_displacement() {
    // mov eax, [bx+0x1234]; mov eax, [bp-0x7000]; mov eax, [si+0x12]
    let bytes = [0x67, 0x8B, 0x87, 0x34, 0x12, 0x67, 0x8B, 0x86, 0x00, 0x90, 0x67, 0x8B, 0x44, 0x12];
    let mut dec = Decoder::with_ip(32, &bytes, 0x1000, DecoderOptions::NONE);
    let mut sizes = Vec::new();
    for ins in &mut dec {
        assert_eq!(mem_class(&ins), MemClass::Guarded, "{ins:?}");
        let ea = guard_accesses(&ins).unwrap()[0].ea.unwrap();
        sizes.push(ea.displ_size);
        let lea = Instruction::with2(Code::Lea_r32_m, Register::ECX, ea).unwrap();
        let mut a = CodeAssembler::new(32).unwrap();
        a.add_instruction(lea).unwrap();
        let out = a.assemble(0).unwrap_or_else(|e| panic!("{ins:?}: {e}"));
        let back = Decoder::with_ip(32, &out, 0, DecoderOptions::NONE).decode();
        assert_eq!((back.memory_base(), back.memory_index(), back.memory_displacement32()), (ins.memory_base(), ins.memory_index(), ins.memory_displacement32()), "{ins:?}");
    }
    assert_eq!(sizes, [2, 2, 1]);
}

/// How a memory watch treats an opmasked (AVX-512) instruction with a memory operand.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskedMem {
    /// Element-wise moves (scalar ones use mask bit 0).
    Move,
    /// Widening loads and narrowing stores: one memory element per lane.
    Convert,
    /// Broadcast loads: lane `i` reads memory element `i % elements`.
    Broadcast,
    /// Compress/expand: the first popcount(mask) memory elements.
    Contiguous,
    /// Gathers and scatters (lane addresses).
    Vsib,
    /// Not supported: whether masked-off elements are read depends on the instruction's
    /// exception class (fault suppression), which isn't modeled.
    Excluded,
}

pub fn masked_mem(code: Code) -> MaskedMem {
    use Mnemonic::*;
    use iced_x86::OpCodeOperandKind as K;
    let info = code.op_code();
    if (0..info.op_count()).any(|i| {
        matches!(info.op_kind(i), K::mem_vsib32x | K::mem_vsib64x | K::mem_vsib32y | K::mem_vsib64y | K::mem_vsib32z | K::mem_vsib64z)
    }) {
        return MaskedMem::Vsib;
    }
    match code.mnemonic() {
        Vmovaps | Vmovapd | Vmovups | Vmovupd | Vmovdqa32 | Vmovdqa64 | Vmovdqu8 | Vmovdqu16 | Vmovdqu32 | Vmovdqu64 | Vmovss | Vmovsd
        | Vmovsh => MaskedMem::Move,
        Vpmovqb | Vpmovsqb | Vpmovusqb | Vpmovqw | Vpmovsqw | Vpmovusqw | Vpmovqd | Vpmovsqd | Vpmovusqd | Vpmovdb | Vpmovsdb | Vpmovusdb
        | Vpmovdw | Vpmovsdw | Vpmovusdw | Vpmovwb | Vpmovswb | Vpmovuswb | Vpmovzxbw | Vpmovzxbd | Vpmovzxbq | Vpmovzxwd | Vpmovzxwq
        | Vpmovzxdq | Vpmovsxbw | Vpmovsxbd | Vpmovsxbq | Vpmovsxwd | Vpmovsxwq | Vpmovsxdq => MaskedMem::Convert,
        Vbroadcastss | Vbroadcastsd | Vbroadcastf32x2 | Vbroadcastf32x4 | Vbroadcastf64x2 | Vbroadcastf32x8 | Vbroadcastf64x4
        | Vbroadcasti32x2 | Vbroadcasti32x4 | Vbroadcasti64x2 | Vbroadcasti32x8 | Vbroadcasti64x4 | Vpbroadcastb | Vpbroadcastw
        | Vpbroadcastd | Vpbroadcastq => MaskedMem::Broadcast,
        Vcompressps | Vcompresspd | Vpcompressb | Vpcompressw | Vpcompressd | Vpcompressq | Vexpandps | Vexpandpd | Vpexpandb | Vpexpandw
        | Vpexpandd | Vpexpandq => MaskedMem::Contiguous,
        _ => MaskedMem::Excluded,
    }
}

/// The data accesses an instruction makes (iced's instruction info: explicit and implicit).
pub fn data_accesses(ins: &Instruction) -> Vec<iced_x86::UsedMemory> {
    use Mnemonic::*;
    if matches!(
        ins.mnemonic(),
        Lea | Nop | Prefetch | Prefetchw | Prefetchwt1 | Prefetchnta | Prefetcht0 | Prefetcht1 | Prefetcht2 | Clflush | Clflushopt | Clwb | Cldemote
    ) {
        return Vec::new();
    }
    let mut factory = InstructionInfoFactory::new();
    factory.info(ins).used_memory().iter().filter(|m| m.access() != iced_x86::OpAccess::NoMemAccess).copied().collect()
}

/// One access an inline guard checks: its address as LEA computes it from the registers before
/// the instruction (or an absolute one), its size and FS/GS base.
#[derive(Clone, Copy, Debug)]
pub struct GuardAccess {
    pub ea: Option<MemoryOperand>,
    pub absolute: u64,
    pub size: i32,
    pub seg: Option<u64>,
}

/// The most accesses one guard checks.
const GUARD_ACCESSES: usize = 4;

/// The accesses of an instruction an inline guard can check before it runs, a superset of what it
/// touches (a masked or broadcast operand whole), or None if one needs the dispatcher: an address
/// LEA can't form (XLAT's AL, VSIB, 16-bit indexes), a size iced doesn't give, REP strings (their
/// span), ENTER (its frame copies), and instructions the dispatcher emulates.
pub fn guard_accesses(ins: &Instruction) -> Option<Vec<GuardAccess>> {
    let segment_register = (0..ins.op_count()).any(|i| ins.op_kind(i) == OpKind::Register && ins.op_register(i).is_segment_register());
    if ins.is_vsib()
        || segment_register
        || is_fpu_env_save(ins)
        || is_far(ins)
        || ins.mnemonic() == Mnemonic::Enter
        || (ins.is_string_instruction() && (ins.has_rep_prefix() || ins.has_repne_prefix()))
        || matches!(ins.flow_control(), FlowControl::Interrupt | FlowControl::Exception)
    {
        return None;
    }
    let accesses = data_accesses(ins);
    if accesses.is_empty() || accesses.len() > GUARD_ACCESSES {
        return None;
    }
    let gpr = |r: Register| r.is_gpr16() || r.is_gpr32() || r.is_gpr64();
    accesses
        .iter()
        .map(|m| {
            let size = m.memory_size().size();
            let (base, index) = (m.base(), m.index());
            if !(1..=64).contains(&size) || !(base == Register::None || base == Register::RIP || base == Register::EIP || gpr(base)) {
                return None;
            }
            if !(index == Register::None || index.is_gpr32() || index.is_gpr64()) {
                return None;
            }
            let seg = match m.segment() {
                Register::FS => Some(OFF_FS_BASE),
                Register::GS => Some(OFF_GS_BASE),
                _ => None,
            };
            let disp = m.displacement() as i64;
            let (ea, absolute) = if base == Register::RIP || base == Register::EIP {
                // iced gives the absolute target (the host RIP would be wrong here).
                (None, ins.ip_rel_memory_address())
            } else if base == Register::None && index == Register::None {
                (None, m.displacement())
            } else {
                let displ_size = if disp == 0 {
                    0
                } else if i8::try_from(disp).is_ok() {
                    1
                } else if base.is_gpr64() || index.is_gpr64() {
                    8
                } else if base.is_gpr16() || index.is_gpr16() {
                    2
                } else {
                    4
                };
                (Some(MemoryOperand::new(base, index, m.scale(), disp, displ_size, false, Register::None)), 0)
            };
            Some(GuardAccess { ea, absolute, size: size as i32, seg })
        })
        .collect()
}

pub fn mem_class(ins: &Instruction) -> MemClass {
    if data_accesses(ins).is_empty() {
        MemClass::None
    } else if guard_accesses(ins).is_some() {
        MemClass::Guarded
    } else {
        MemClass::Exit
    }
}

/// A GPR (by index) that the instruction neither reads nor writes, explicitly or implicitly.
fn scratch_for(ins: &Instruction, mode: Mode) -> Option<usize> {
    let mut factory = InstructionInfoFactory::new();
    let info = factory.info(ins);
    let mut used = [false; 16];
    for u in info.used_registers() {
        let f = u.register().full_register();
        if f.is_gpr64() {
            used[f.number()] = true;
        }
    }
    for r in [ins.memory_base(), ins.memory_index()] {
        if r != Register::None && r.full_register().is_gpr64() {
            used[r.full_register().number()] = true;
        }
    }
    used[4] = true; // never RSP
    let n = if mode == Mode::X64 { 16 } else { 8 };
    (0..n).find(|&i| !used[i])
}

fn unsupported_reason(ins: &Instruction) -> Option<&'static str> {
    use Mnemonic::*;
    let has_string_mem = (0..ins.op_count()).any(|i| {
        matches!(
            ins.op_kind(i),
            OpKind::MemorySegSI
                | OpKind::MemorySegESI
                | OpKind::MemorySegRSI
                | OpKind::MemorySegDI
                | OpKind::MemorySegEDI
                | OpKind::MemorySegRDI
        )
    });
    if has_string_mem && matches!(ins.segment_prefix(), Register::FS | Register::GS) {
        return Some("string instruction with an fs:/gs: override");
    }
    if ins.mnemonic() == Xlatb && matches!(seg_of(ins), Register::FS | Register::GS) {
        return Some("xlat with an fs:/gs: override");
    }
    let sreg_operand = (0..ins.op_count()).any(|i| ins.op_kind(i) == OpKind::Register && ins.op_register(i).is_segment_register());
    if sreg_operand && !matches!(ins.mnemonic(), Mov | Push | Pop) {
        return Some("segment register operand");
    }
    match ins.mnemonic() {
        Swapgs | Lfs | Lgs | Lss | Les | Lds => Some("segment base/selector instruction"),
        // These interpret selectors through the *host's* descriptor tables. SGDT, SIDT, SLDT, STR
        // and SMSW run natively: a native process sees the same values, unless the host's UMIP
        // makes them fault, as it would for that process.
        Lar | Lsl | Verr | Verw => Some("descriptor-table instruction"),
        Xbegin | Xabort | Xend => Some("transactional memory"),
        Enclu | Enclv => Some("SGX"),
        _ => None,
    }
}

fn gpr32(i: usize) -> AsmRegister32 {
    [eax, ecx, edx, ebx, esp, ebp, esi, edi, r8d, r9d, r10d, r11d, r12d, r13d, r14d, r15d][i]
}

/// Whether the instruction writes memory (explicitly or implicitly: push, call, REP stores, ...).
fn writes_memory(ins: &Instruction) -> bool {
    use iced_x86::OpAccess::*;
    let mut factory = InstructionInfoFactory::new();
    factory.info(ins).used_memory().iter().any(|m| matches!(m.access(), Write | CondWrite | ReadWrite | ReadCondWrite))
}

/// Instructions that store the x87 last-instruction pointer (FIP).
pub fn is_fpu_env_save(ins: &Instruction) -> bool {
    use Mnemonic::*;
    matches!(ins.mnemonic(), Fnstenv | Fstenv | Fnsave | Fsave | Fxsave | Fxsave64 | Xsave | Xsave64 | Xsaveopt | Xsaveopt64 | Xsavec | Xsavec64 | Xsaves | Xsaves64)
}

pub fn is_far(ins: &Instruction) -> bool {
    use Mnemonic::*;
    matches!(ins.mnemonic(), Retf | Iret | Iretd | Iretq)
        || matches!(ins.op0_kind(), OpKind::FarBranch16 | OpKind::FarBranch32)
        || ins.is_jmp_far_indirect()
        || ins.is_call_far_indirect()
}

/// Translate the block at `pc`. On a guest-visible problem at the very first instruction
/// (fetch fault, invalid opcode) returns that exit instead of a translation.
pub fn translate(env: &Env, pc: u64, mode: Mode, host_ip: u64) -> Result<Output, Exit> {
    let mut em = Em::new(env, mode);
    if env.checked && (env.executable)(pc, 1) {
        let page_end = (pc & !(PAGE - 1)) + PAGE;
        let end = if (env.executable)(page_end, 1) { page_end + 15 } else { page_end };
        // SAFETY: [pc, end) is executable guest memory, so mapped and host-readable.
        em.source = unsafe { core::slice::from_raw_parts(pc as *const u8, (end - pc) as usize) }.to_vec();
    }
    let entry = em.ibl_entry(pc);
    em.entry = Some(entry);
    let policy = env.policy;
    // A hooked block start: the block is just the hook exit.
    if policy.hooked(pc) && env.skip_hook_at != Some(pc) {
        em.exit_site(pc, Exit::Hook { pc }, pc);
        return finish(em, host_ip, pc, Vec::new(), false);
    }
    if env.checked {
        em.check_point(pc, pc);
    }
    if policy.counted {
        em.entry_check(pc);
    }
    // After the entry checks: a block that doesn't run (stop, budget, changed source) isn't reported.
    if policy.block_hook && !env.skip_block_hook {
        em.block_hook(pc);
    }
    match env.coverage {
        Some(CoverageTarget::Block) => {
            let mut store = em.a.create_label();
            em.op(pc, 0, |a| {
                a.set_label(&mut store).unwrap();
                a.mov(byte_ptr(0u64), 1).unwrap();
            });
            em.coverage_store = Some(store);
        }
        Some(CoverageTarget::Edge { map_base, cur_loc }) => {
            em.emit_edge_coverage(pc, map_base, cur_loc);
        }
        None => {}
    }
    let mut ip = pc;
    let mut count = 0;
    let mut guest_pcs = Vec::new();
    // Where the block falls through to if it ends without a branch.
    let mut fallthrough: Option<u64> = None;

    let max_insns = if policy.single_step || env.step { 1 } else { env.max_insns };
    while count < max_insns {
        // A hooked instruction starts its own block.
        if count > 0 && policy.hooked(ip) {
            fallthrough = Some(ip);
            break;
        }
        // Fetch: decode from executable guest memory only; an instruction may cross into the next
        // page only if that page is executable too.
        let page_end = (ip & !(PAGE - 1)) + PAGE;
        if !(env.executable)(ip, 1) {
            if count == 0 {
                return Err(Exit::Fault { pc: ip, fault: Fault::Access { addr: ip, access: Access::Execute } });
            }
            fallthrough = Some(ip);
            break;
        }
        let avail = if (env.executable)(page_end, 1) { page_end + 15 - ip } else { page_end - ip };
        let len = avail.min(15) as usize;
        let bytes = if em.env.checked {
            &em.source[(ip - pc) as usize..][..len]
        } else {
            // SAFETY: [ip, ip+len) is mapped guest memory (checked above) and host-readable.
            unsafe { core::slice::from_raw_parts(ip as *const u8, len) }
        };
        let mut instruction_bytes = [0; 15];
        instruction_bytes[..len].copy_from_slice(bytes);
        let mut dec = Decoder::with_ip(mode.bitness(), &instruction_bytes[..len], ip, DecoderOptions::NONE);
        let ins = dec.decode();
        if ins.is_invalid() {
            if count > 0 {
                fallthrough = Some(ip); // let the next block report it precisely
                break;
            }
            let fault = if dec.last_error() == iced_x86::DecoderError::NoMoreBytes {
                Fault::Access { addr: page_end, access: Access::Execute }
            } else {
                Fault::InvalidOpcode
            };
            return Err(Exit::Fault { pc: ip, fault });
        }
        let next = ins.next_ip();
        // Keep loop/jcxz-family instructions at block starts: unusual address/operand-size forms
        // can then be rejected at their own PC without discarding earlier guest instructions.
        if count > 0 && matches!(ins.mnemonic(), Loop | Loope | Loopne | Jcxz | Jecxz | Jrcxz) {
            fallthrough = Some(ip);
            break;
        }
        count += 1;
        guest_pcs.push(ip);
        em.source_end = em.source_end.max(next);

        if matches!(ins.mnemonic(), Rdfsbase | Rdgsbase | Wrfsbase | Wrgsbase) {
            em.segment_base_access(ip, &ins);
            ip = next;
            if next >= page_end || count == max_insns {
                fallthrough = Some(next);
                break;
            }
            continue;
        }
        if let Some(reason) = unsupported_reason(&ins) {
            em.exit_site(ip, Exit::Unsupported { pc: ip, reason }, ip);
            break;
        }
        if ins.is_ip_rel_memory_operand() {
            let t = ins.ip_rel_memory_address();
            let reach = |from: u64| (t as i64).wrapping_sub(from as i64).unsigned_abs() < 0x7FF0_0000;
            if !(reach(env.cache_lo) && reach(env.cache_hi)) {
                em.exit_site(ip, Exit::Unsupported { pc: ip, reason: "RIP-relative operand out of cache reach (far lowering not implemented yet)" }, ip);
                break;
            }
        }
        if policy.mem_watch && env.skip_mem_at != Some(ip) {
            match mem_class(&ins) {
                MemClass::None => {}
                MemClass::Guarded => em.mem_guard(&ins),
                // The block goes on as without the watch (its extent is what a block hook
                // reports); the dispatcher continues after the site in a temporary block.
                MemClass::Exit => em.mem_watch_site(&ins),
            }
        }
        if is_far(&ins) {
            em.site(ip, SiteKind::Far { ins });
            break;
        }
        // Segment register moves: reads become constants, loads go to the dispatcher.
        let sreg = |i: u32| ins.op_kind(i) == OpKind::Register && ins.op_register(i).is_segment_register();
        if ins.op_count() >= 1 && (sreg(0) || (ins.op_count() == 2 && sreg(1))) {
            if sreg(0) && ins.mnemonic() != Mnemonic::Push {
                em.site(ip, SiteKind::SegLoad { ins });
                break;
            }
            let r = if sreg(0) { ins.op0_register() } else { ins.op1_register() };
            let value = env.selectors[(r.number()) % 6];
            if let Err(reason) = em.sreg_read(&ins, value) {
                em.exit_site(ip, Exit::Unsupported { pc: ip, reason }, ip);
                break;
            }
            ip = next;
            if next >= page_end || count == max_insns {
                fallthrough = Some(next);
                break;
            }
            continue;
        }

        use Mnemonic::*;
        if is_fpu_env_save(&ins) {
            // Run it natively, then fix up the FIP it stored (rewritten fs:/gs: operands excluded).
            if needs_seg_rewrite(&ins) {
                em.exit_site(ip, Exit::Unsupported { pc: ip, reason: "x87 state save through fs:/gs:" }, ip);
                break;
            }
            // Our own FXSAVE first records the untruncated FIP: before the guest's save, because
            // fnsave/fsave reinitialize the FPU afterwards. State saves don't change FIP, and the
            // scratch store into the context can't fault, so ordering is unaffected.
            let scratch = env.ctx + OFF_FX_SCRATCH;
            let x64 = mode == Mode::X64;
            // FXSAVE gives the full 64-bit FIP on Intel; AMD only stores it there with an exception
            // pending, so also take FNSTENV's 32-bit FIP (FLDENV undoes FNSTENV's exception masking).
            em.op(ip, 0, |a| {
                if x64 {
                    a.fxsave64(ptr(scratch)).unwrap();
                    a.fnstenv(ptr(scratch + 512)).unwrap();
                    a.fldenv(ptr(scratch + 512)).unwrap();
                } else {
                    a.fxsave(ptr(scratch as u32)).unwrap();
                    a.fnstenv(ptr(scratch as u32 + 512)).unwrap();
                    a.fldenv(ptr(scratch as u32 + 512)).unwrap();
                }
            });
            em.op(ip, 0, |a| a.add_instruction(unanchored(&ins)).unwrap());
            em.site(ip, SiteKind::FipFixup { ins });
            break;
        }
        if matches!(ins.mnemonic(), Mnemonic::Popf | Mnemonic::Popfd | Mnemonic::Popfq)
            || (policy.single_step && matches!(ins.mnemonic(), Mnemonic::Pushf | Mnemonic::Pushfd | Mnemonic::Pushfq))
        {
            em.site(ip, SiteKind::Flags { ins });
            break;
        }
        let trapped = match ins.mnemonic() {
            Cpuid => Some(TrapInsn::Cpuid),
            Rdtsc => Some(TrapInsn::Rdtsc),
            Rdtscp => Some(TrapInsn::Rdtscp),
            Xgetbv => Some(TrapInsn::Xgetbv),
            _ => None,
        };
        em.trappable |= trapped.is_some();
        if let Some(t) = trapped.filter(|t| policy.traps.contains(t)) {
            em.exit_site(ip, Exit::Trap { insn: t, pc: ip, next }, next);
            break;
        }
        let trap = |vector: u8| Exit::Interrupt { vector, pc: ip, next };
        let special = match ins.mnemonic() {
            Syscall if mode == Mode::X64 => Some((Exit::Syscall { pc: ip, next }, next)),
            Sysenter if mode == Mode::X86 => Some((Exit::Syscall { pc: ip, next }, next)),
            Syscall | Sysenter | Sysret | Sysexit => Some((Exit::Fault { pc: ip, fault: Fault::InvalidOpcode }, ip)),
            Int3 => Some((trap(3), next)),
            Int1 => Some((trap(1), next)),
            Int => Some((trap(ins.immediate8()), next)),
            Into if mode == Mode::X86 => {
                em.exit_site(ip, Exit::Unsupported { pc: ip, reason: "into" }, ip);
                break;
            }
            Ud0 | Ud1 | Ud2 => Some((Exit::Fault { pc: ip, fault: Fault::InvalidOpcode }, ip)),
            Hlt | Cli | Sti | In | Out | Insb | Insw | Insd | Outsb | Outsw | Outsd => Some((Exit::Fault { pc: ip, fault: Fault::Privileged }, ip)),
            _ => None,
        };
        if let Some((exit, resume)) = special {
            em.exit_site(ip, exit, resume);
            break;
        }

        // Single-stepping a REP string instruction: one iteration per step, like the hardware.
        if (policy.single_step || env.step) && (ins.has_rep_prefix() || ins.has_repe_prefix() || ins.has_repne_prefix()) && ins.is_string_instruction() {
            em.rep_step(&ins);
            break;
        }

        match ins.flow_control() {
            FlowControl::Next => {
                if needs_seg_rewrite(&ins) {
                    if let Err(r) = em.seg_rewrite(&ins) {
                        em.exit_site(ip, Exit::Unsupported { pc: ip, reason: r }, ip);
                        break;
                    }
                } else if ins.is_ip_rel_memory_operand() {
                    em.op(ip, 0, |a| a.add_instruction(unanchored(&ins)).unwrap());
                } else {
                    em.op(ip, 0, |a| a.db(&instruction_bytes[..ins.len()]).unwrap());
                }
                // Checked code: a store may have changed the rest of this block's source.
                if env.checked && writes_memory(&ins) {
                    em.check_point(ip, next);
                }
                // A serializing instruction is how another core synchronizes with cross-modified
                // code (SDM 8.1.3): what follows it must pass a fresh source check.
                if env.checked && matches!(ins.mnemonic(), Mnemonic::Cpuid | Mnemonic::Serialize) {
                    fallthrough = Some(next);
                    break;
                }
                ip = next;
                if next >= page_end {
                    fallthrough = Some(next); // don't run past the page we validated
                    break;
                }
                if count == max_insns {
                    fallthrough = Some(next);
                }
            }
            FlowControl::UnconditionalBranch => {
                em.link(ip, ins.near_branch_target(), None);
                break;
            }
            FlowControl::ConditionalBranch => {
                let target = ins.near_branch_target();
                if ins.condition_code() != ConditionCode::None && matches!(ins.mnemonic(), Jo | Jno | Jb | Jae | Je | Jne | Jbe | Ja | Js | Jns | Jp | Jnp | Jl | Jge | Jle | Jg) {
                    em.link(ip, target, Some(ins.condition_code() as u8 - 1));
                    em.link(ip, next, None);
                } else {
                    // loop/loopcc/jcxz-family: keep the instruction, retargeted at a local link jump.
                    let mut taken = em.a.create_label();
                    let before = em.a.instructions().len();
                    let ok = match ins.mnemonic() {
                        Loop => em.a.loop_(taken).is_ok(),
                        Loope => em.a.loope(taken).is_ok(),
                        Loopne => em.a.loopne(taken).is_ok(),
                        Jrcxz => em.a.jrcxz(taken).is_ok(),
                        Jecxz => em.a.jecxz(taken).is_ok(),
                        _ => false,
                    };
                    // The 16-bit-address forms (addr32 in x64, jcxz) would need different encodings.
                    if !ok || ins.code() != em.a.instructions()[before].code() {
                        return Err(Exit::Unsupported { pc: ip, reason: "unusual loop/jcxz form" });
                    }
                    em.metas.push(Meta { guest_pc: ip, restore: 0, seg: NO_SEG });
                    em.link(ip, next, None);
                    // A zero-byte anchor for `taken`: the link jump carries its own label.
                    em.op(ip, 0, |a| {
                        a.set_label(&mut taken).unwrap();
                        a.zero_bytes().unwrap();
                    });
                    em.link(ip, target, None);
                }
                break;
            }
            FlowControl::Call => {
                em.push_return(ip, next, 0);
                em.link(ip, ins.near_branch_target(), None);
                break;
            }
            FlowControl::IndirectBranch | FlowControl::IndirectCall => {
                em.spill2(ip);
                if let Err(r) = em.load_target(&ins) {
                    em.exit_site(ip, Exit::Unsupported { pc: ip, reason: r }, ip);
                    break;
                }
                if ins.flow_control() == FlowControl::IndirectCall {
                    // A faulting push leaves the target in RCX: restore it.
                    em.push_return(ip, next, 1 << SPILL_RCX);
                }
                em.ibl_tail(ip);
                break;
            }
            FlowControl::Return => {
                // Near ret (retf/iret are far transfers, handled above).
                if ins.code() != Code::Retnq && ins.code() != Code::Retnq_imm16 && ins.code() != Code::Retnd && ins.code() != Code::Retnd_imm16 {
                    em.exit_site(ip, Exit::Unsupported { pc: ip, reason: "16-bit near ret" }, ip);
                    break;
                }
                em.spill2(ip);
                let x64 = em.x64();
                em.op(ip, 0, |a| if x64 { a.pop(rcx).unwrap() } else { a.pop(ecx).unwrap() });
                if ins.op_count() == 1 {
                    let n = ins.immediate16() as i32;
                    em.op(ip, 1 << SPILL_RCX, |a| if x64 { a.lea(rsp, qword_ptr(rsp + n)).unwrap() } else { a.lea(esp, dword_ptr(esp + n)).unwrap() });
                }
                em.ibl_tail(ip);
                break;
            }
            FlowControl::Interrupt | FlowControl::Exception | FlowControl::XbeginXabortXend => {
                em.exit_site(ip, Exit::Unsupported { pc: ip, reason: "interrupt/exception-class instruction" }, ip);
                break;
            }
        }
    }
    if let Some(ft) = fallthrough {
        em.link(ft, ft, None);
    }
    let counted = policy.counted;
    finish(em, host_ip, pc, guest_pcs, counted)
}

fn finish(mut em: Em, host_ip: u64, block_pc: u64, guest_pcs: Vec<u64>, counted: bool) -> Result<Output, Exit> {
    let (mode, ctx, exit_stub) = (em.mode, em.env.ctx, em.env.exit_stub);

    // Check-mode source checks, now that the block's source extent is known.
    let snapshot = if em.env.checked && em.source_end > block_pc {
        let mut source = core::mem::take(&mut em.source);
        source.truncate((em.source_end - block_pc) as usize);
        source
    } else {
        Vec::new()
    };
    for (mut stub, resume, from, fail_pc, entry) in core::mem::take(&mut em.checks) {
        // Guest instructions from `fail_pc` on haven't run (a block's pcs ascend: it never leaves
        // its page backwards).
        // (Only a counted block was charged.)
        let tail = if entry || !counted { 0 } else { guest_pcs.iter().filter(|&&g| g >= fail_pc).count() };
        em.a.set_label(&mut stub).unwrap();
        let fail = em.a.create_label();
        let (lo, hi) = (block_pc, em.source_end);
        em.emit_source_check(fail_pc, from, &snapshot[(from.min(hi) - lo) as usize..], fail);
        em.op(fail_pc, 0, |a| a.jmp(resume).unwrap());
        let mut fail = fail;
        em.a.set_label(&mut fail).unwrap();
        let (sa, sc) = (em.slot(SPILL_RAX), em.slot(SPILL_RCX));
        let x64 = em.x64();
        em.op(fail_pc, 0, |a| {
            if x64 {
                a.mov(rax, sa).unwrap();
                a.mov(rcx, sc).unwrap();
            } else {
                a.mov(eax, sa).unwrap();
                a.mov(ecx, sc).unwrap();
            }
        });
        em.site(fail_pc, SiteKind::CheckFail { pc: fail_pc, lo, hi, entry, tail });
    }

    // Stubs for link sites: the initial target of each patchable link jump.
    let mut links = core::mem::take(&mut em.links);
    for (_, stub, _, id) in links.iter_mut() {
        // Set the stored label itself: label_ip() needs the label value set_label updated.
        em.a.set_label(stub).unwrap();
        em.op(0, 0, |a| Em::emit_exit(a, mode, ctx, exit_stub, reason::LINK | ((*id as u64) << 8)));
    }
    for (l, v) in core::mem::take(&mut em.consts) {
        let mut l = l;
        em.a.set_label(&mut l).unwrap();
        if mode == Mode::X64 {
            em.op(0, 0, |a| a.dq(&[v]).unwrap());
        } else {
            em.op(0, 0, |a| a.dd(&[v as u32]).unwrap());
        }
    }

    let mut res = em
        .a
        .assemble_options(host_ip, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS)
        .map_err(|e| {
            if cfg!(debug_assertions) { eprintln!("umi: block encoding failed: {e}"); }
            Exit::Unsupported { pc: block_pc, reason: "block encoding failed" }
        })?;
    let mut code = core::mem::take(&mut res.inner.code_buffer);
    if counted {
        // Patch the budget charge markers with the block's instruction count.
        let n = guest_pcs.len() as i32;
        for (mark, val) in [(SUB_MARK, -n), (ADD_MARK, n)] {
            let pos = code.windows(4).position(|w| w == mark.to_le_bytes()).expect("budget marker");
            code[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
        }
    }

    let mut sites: Vec<(usize, Site)> = Vec::new();
    for (at, stub, kind, id) in &links {
        let at_ip = res.label_ip(at).unwrap();
        let stub_ip = res.label_ip(stub).unwrap();
        let off = (at_ip - host_ip) as usize;
        let len = if code[off] == 0xE9 { 5 } else { 6 };
        let rel = (stub_ip as i64 - (at_ip as i64 + len as i64)) as i32;
        code[off + len - 4..off + len].copy_from_slice(&rel.to_le_bytes());
        sites.push((*id, Site { kind: *kind, patch: (off + len - 4) as u64, mode, orig: None }));
    }
    for (kind, id) in &em.exits {
        let mut kind = *kind;
        if let SiteKind::MemWatch { ins, tail, cont, .. } = &mut kind {
            let pc = ins.ip();
            *tail = if counted { guest_pcs.iter().filter(|&&g| g >= pc).count() } else { 0 };
            *cont = guest_pcs.iter().filter(|&&g| g > pc).count();
        }
        if let SiteKind::BlockHook { size, insns, body, .. } = &mut kind {
            *size = em.source_end.saturating_sub(block_pc) as u32;
            *insns = guest_pcs.len() as u32;
            *body = res.label_ip(&em.block_body.expect("block hook body")).unwrap() - host_ip;
        }
        sites.push((*id, Site { kind, patch: 0, mode, orig: None }));
    }
    sites.sort_by_key(|s| s.0);
    debug_assert!(sites.iter().enumerate().all(|(i, s)| s.0 == em.env.first_site + i));
    let entry_offset = em.entry.map_or(0, |l| (res.label_ip(&l).unwrap() - host_ip) as u32);
    let coverage_slot_offset = em.coverage_store.map(|label| {
        let offset = (res.label_ip(&label).unwrap() - host_ip) as usize;
        let mut decoder = Decoder::with_ip(mode.bitness(), &code[offset..], host_ip + offset as u64, DecoderOptions::NONE);
        let instruction = decoder.decode();
        let constants = decoder.get_constant_offsets(&instruction);
        debug_assert_eq!(constants.displacement_size(), 4);
        offset + constants.displacement_offset()
    });
    let offsets = res.inner.new_instruction_offsets;
    debug_assert_eq!(offsets.len(), em.metas.len());
    Ok(Output { code, coverage_slot_offset, offsets, metas: em.metas, sites: sites.into_iter().map(|s| s.1).collect(), guest_pcs, counted, entry_offset, source_end: em.source_end, snapshot, trappable: em.trappable })
}

/// The IBL miss stub for `mode` (target in RCX, RAX/RCX spilled): what empty table entries point to.
pub fn ibl_miss_stub(ctx: u64, exit_stub: u64, mode: Mode) -> CodeAssembler {
    let mut a = CodeAssembler::new(mode.bitness()).unwrap();
    let slot = |i: usize| Context::spill_addr(ctx, i);
    if mode == Mode::X64 {
        a.mov(qword_ptr(ctx + OFF_IBL_TARGET), rcx).unwrap();
        a.mov(rax, qword_ptr(slot(SPILL_RAX))).unwrap();
        a.mov(rcx, qword_ptr(slot(SPILL_RCX))).unwrap();
    } else {
        a.mov(dword_ptr((ctx + OFF_IBL_TARGET) as u32), ecx).unwrap();
        a.mov(dword_ptr((ctx + OFF_IBL_TARGET) as u32 + 4), 0).unwrap();
        a.mov(eax, dword_ptr(slot(SPILL_RAX) as u32)).unwrap();
        a.mov(ecx, dword_ptr(slot(SPILL_RCX) as u32)).unwrap();
    }
    Em::emit_exit(&mut a, mode, ctx, exit_stub, reason::IBL_MISS);
    a
}

#[cfg(test)]
mod mem_class_tests {
    use super::*;
    use iced_x86::OpCodeOperandKind as K;

    /// An instruction of `code` with every memory operand present (base RAX, VSIB index register
    /// of the right width).
    fn sample(code: Code) -> Instruction {
        let info = code.op_code();
        let mut ins = Instruction::default();
        ins.set_code(code);
        for i in 0..info.op_count() {
            let kind = info.op_kind(i);
            let vsib = match kind {
                K::mem_vsib32x | K::mem_vsib64x => Some(Register::XMM1),
                K::mem_vsib32y | K::mem_vsib64y => Some(Register::YMM1),
                K::mem_vsib32z | K::mem_vsib64z => Some(Register::ZMM1),
                _ => None,
            };
            // Implicit string and table operands.
            let implicit = match kind {
                K::seg_rSI => Some(OpKind::MemorySegRSI),
                K::es_rDI => Some(OpKind::MemoryESRDI),
                K::seg_rDI => Some(OpKind::MemorySegRDI),
                _ => None,
            };
            if let Some(k) = implicit {
                ins.set_op_kind(i, k);
                continue;
            }
            if kind == K::seg_rBX_al {
                ins.set_op_kind(i, OpKind::Memory);
                ins.set_memory_base(Register::RBX);
                ins.set_memory_index(Register::AL);
                continue;
            }
            if matches!(kind, K::mem | K::mem_offs | K::mem_mpx | K::mem_mib | K::sibmem) || vsib.is_some() {
                ins.set_op_kind(i, OpKind::Memory);
                ins.set_memory_base(Register::RAX);
                if let Some(index) = vsib {
                    ins.set_memory_index(index);
                    ins.set_memory_index_scale(1);
                }
            }
        }
        ins
    }

    /// Every iced instruction: one with a data access is never `MemClass::None`, one without is
    /// (explicit memory operands that access nothing are listed), and `Guarded` instructions are
    /// exactly those whose every access an inline check covers.
    #[test]
    fn every_iced_code_is_classified() {
        let mut counts = [0usize; 3];
        let mut no_access = Vec::new();
        for code in Code::values() {
            let info = code.op_code();
            // MVEX (Knights Corner) isn't decoded by the translator.
            if code == Code::INVALID
                || !info.is_instruction()
                || !(info.mode64() || info.mode32())
                || info.encoding() == iced_x86::EncodingKind::MVEX
            {
                continue;
            }
            let ins = sample(code);
            let accesses = data_accesses(&ins);
            // Accesses of a size iced can't tell need their own footprint (the XSAVE family) or
            // a documented exclusion.
            if accesses.iter().any(|m| m.memory_size().size() == 0) {
                use Mnemonic::*;
                let xsave = matches!(
                    ins.mnemonic(),
                    Xsave | Xsave64 | Xsaveopt | Xsaveopt64 | Xsavec | Xsavec64 | Xsaves | Xsaves64 | Xrstor | Xrstor64 | Xrstors | Xrstors64
                );
                assert!(xsave || mem_watch_exclusion(&ins).is_some(), "{code:?}: an access of unknown size");
            }
            let class = mem_class(&ins);
            counts[class as usize] += 1;
            let explicit = (0..ins.op_count()).any(|i| ins.op_kind(i) == OpKind::Memory);
            let implicit_operand = (0..ins.op_count()).any(|i| matches!(ins.op_kind(i), OpKind::MemorySegRSI | OpKind::MemoryESRDI | OpKind::MemorySegRDI));
            assert!(!implicit_operand || !accesses.is_empty(), "{code:?}: an implicit memory operand without an access");
            assert_eq!(class == MemClass::None, accesses.is_empty(), "{code:?}");
            if explicit && accesses.is_empty() {
                no_access.push(ins.mnemonic());
            }
            if class == MemClass::Guarded {
                // The guard checks each access iced reports, at its full size.
                let guarded = guard_accesses(&ins).expect("guarded");
                assert_eq!(guarded.len(), accesses.len(), "{code:?}");
                for (g, m) in guarded.iter().zip(&accesses) {
                    assert_eq!(g.size as usize, m.memory_size().size(), "{code:?}");
                    if let Some(ea) = g.ea {
                        // Translated with the guest's address registers (samples of 32-bit-only
                        // codes use 64-bit ones).
                        let wide = ea.base.is_gpr64() || ea.index.is_gpr64();
                        let (bitness, lea, dst) = if wide { (64, Code::Lea_r64_m, Register::RCX) } else { (32, Code::Lea_r32_m, Register::ECX) };
                        let mut encoder = iced_x86::Encoder::new(bitness);
                        assert!(encoder.encode(&Instruction::with2(lea, dst, ea).unwrap(), 0x1000).is_ok(), "{code:?}: the guard's LEA {ea:?}");
                    }
                    assert!(m.index() == Register::None || m.index().is_gpr32() || m.index().is_gpr64(), "{code:?}");
                }
                assert!(!ins.is_vsib() && !is_far(&ins) && !is_fpu_env_save(&ins), "{code:?}");
            }
            // REP strings (their span), ENTER (its frame copies), gathers and scatters, and what
            // the dispatcher emulates always exit to the dispatcher.
            let rep_string = ins.is_string_instruction() && (ins.has_rep_prefix() || ins.has_repne_prefix());
            if !accesses.is_empty() && (rep_string || ins.mnemonic() == Mnemonic::Enter || ins.is_vsib() || is_far(&ins)) {
                assert_eq!(class, MemClass::Exit, "{code:?}");
            }
        }
        no_access.sort_by_key(|m| *m as u32);
        no_access.dedup();
        // Explicit memory operands without a data access: address computation, hints and cache
        // maintenance only. Anything new here needs a decision.
        use Mnemonic::*;
        let allowed = [
            // Address computation.
            Lea, Bndmk,
            // Hints and cache maintenance (no architectural data access).
            Nop, Prefetch, Prefetchw, Prefetchwt1, Prefetchnta, Prefetcht0, Prefetcht1, Prefetcht2, Prefetchit0, Prefetchit1,
            Clflush, Clflushopt, Clwb, Cldemote, Vgatherpf0dpd, Vgatherpf0dps, Vgatherpf0qpd, Vgatherpf0qps, Vgatherpf1dpd,
            Vgatherpf1dps, Vgatherpf1qpd, Vgatherpf1qps, Vscatterpf0dpd, Vscatterpf0dps, Vscatterpf0qpd, Vscatterpf0qps,
            Vscatterpf1dpd, Vscatterpf1dps, Vscatterpf1qpd, Vscatterpf1qps, Clevict0, Clevict1, Vprefetch0, Vprefetch1, Vprefetch2,
            Vprefetche0, Vprefetche1, Vprefetche2, Vprefetchenta, Vprefetchnta,
            // Privileged: faults in user mode.
            Invlpg,
            // MPX bound-table accesses: NOPs while MPX is disabled (Windows never enables it).
            Bndldx, Bndstx,
        ];
        let unexpected: Vec<_> = no_access.iter().filter(|m| !allowed.contains(m)).collect();
        assert!(unexpected.is_empty(), "explicit memory operands iced reports no access for: {unexpected:?}");
        assert!(counts.iter().all(|&n| n > 0), "{counts:?}");
    }

    /// Every opmask-capable instruction with a memory operand is classified for memory watches
    /// (`masked_mem`, which the planner uses). The excluded set is pinned: an iced update that adds
    /// one fails here until it is classified.
    #[test]
    fn every_masked_memory_code_is_classified() {
        let mut excluded = Vec::new();
        let mut supported = 0;
        for code in Code::values() {
            let info = code.op_code();
            if code == Code::INVALID || !info.is_instruction() || info.encoding() == iced_x86::EncodingKind::MVEX || !info.can_use_op_mask_register() {
                continue;
            }
            let memory = (0..info.op_count()).any(|i| format!("{:?}", info.op_kind(i)).contains("mem"));
            if !memory {
                continue;
            }
            match masked_mem(code) {
                MaskedMem::Excluded => excluded.push(code.mnemonic()),
                _ => supported += 1,
            }
        }
        assert!(supported > 0);
        excluded.sort_by_key(|m| *m as u32);
        excluded.dedup();
        let names: Vec<String> = excluded.iter().map(|m| format!("{m:?}")).collect();
        let digest = names.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, n| n.bytes().fold(h, |h, b| (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)));
        assert_eq!((names.len(), digest), (EXCLUDED_MASKED, EXCLUDED_MASKED_DIGEST), "excluded: {names:?}");
    }

    const EXCLUDED_MASKED: usize = 499;
    const EXCLUDED_MASKED_DIGEST: u64 = 0xd205_2481_1b5b_c165;
}
