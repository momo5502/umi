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
use crate::state::{Access, Exit, Fault, Mode};
use iced_x86::code_asm::*;
use iced_x86::{BlockEncoderOptions, Code, ConditionCode, Decoder, DecoderOptions, FlowControl, Instruction, MemoryOperand, MemorySize, Mnemonic, OpKind, Register};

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
}

#[derive(Clone, Copy, Debug)]
pub enum SiteKind {
    /// Direct branch to `target`; patched to jump straight to the target's translation.
    Link { target: u64 },
    /// Exit to the embedder with this exit; `rip` is set to `resume`.
    Exit { exit: Exit, resume: u64 },
    /// A far transfer (far jmp/call, retf, iret), emulated by the dispatcher.
    Far { ins: Instruction },
}

#[derive(Clone, Copy, Debug)]
pub struct Site {
    pub kind: SiteKind,
    /// Address of the rel32 field to patch (Link sites only).
    pub patch: u64,
    /// Mode of the block containing the site (link targets are in the same mode).
    pub mode: Mode,
}

pub struct Block {
    #[allow(dead_code)] // for invalidation by guest range (SMC, P1)
    pub guest_pc: u64,
    #[allow(dead_code)]
    pub mode: Mode,
    pub host: u64,
    pub size: u32,
    /// Host offset of each emitted instruction; parallel to `metas`.
    pub offsets: Vec<u32>,
    pub metas: Vec<Meta>,
}

impl Block {
    /// Recovery metadata for a host PC inside this block.
    pub fn meta_at(&self, host_pc: u64) -> Option<Meta> {
        let off = host_pc.checked_sub(self.host)? as u32;
        let i = self.offsets.partition_point(|&o| o <= off).checked_sub(1)?;
        Some(self.metas[i])
    }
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
}

pub struct Output {
    pub code: Vec<u8>,
    pub offsets: Vec<u32>,
    pub metas: Vec<Meta>,
    /// New sites, with `patch` as an offset into `code` (rebased by the caller).
    pub sites: Vec<Site>,
    pub guest_insns: usize,
}

const R_RDX: u8 = 1 << SPILL_RDX;
const R_ALL: u8 = (1 << SPILL_RAX) | (1 << SPILL_RCX) | (1 << SPILL_RDX);

/// Scratch registers for rewritten sequences, by mode.
#[derive(Clone, Copy)]
struct Regs {
    a: AsmRegister64,
    c: AsmRegister64,
    d: AsmRegister64,
    a32: AsmRegister32,
    c32: AsmRegister32,
    d32: AsmRegister32,
}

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
            self.metas.push(Meta { guest_pc: pc, restore });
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
                a.jmp(exit_stub).unwrap();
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

    fn regs(&self) -> Regs {
        Regs { a: rax, c: rcx, d: rdx, a32: eax, c32: ecx, d32: edx }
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

    fn constant(&mut self, value: u64) -> CodeLabel {
        let l = self.a.create_label();
        self.consts.push((l, value));
        l
    }

    fn spill3(&mut self, pc: u64) {
        let (sa, sc, sd) = (self.slot(SPILL_RAX), self.slot(SPILL_RCX), self.slot(SPILL_RDX));
        let r = self.regs();
        let x64 = self.x64();
        self.op(pc, 0, |a| {
            if x64 {
                a.mov(sa, r.a).unwrap();
                a.mov(sc, r.c).unwrap();
                a.mov(sd, r.d).unwrap();
            } else {
                a.mov(sa, r.a32).unwrap();
                a.mov(sc, r.c32).unwrap();
                a.mov(sd, r.d32).unwrap();
            }
        });
    }

    /// Flags-free IBL on a target in (R/E)DX. RAX/RCX/RDX are spilled; both paths restore them.
    fn ibl_tail(&mut self, pc: u64) {
        let table = self.env.ibl_table as i32;
        let (sa, sc, sd, sj) = (self.slot(SPILL_RAX), self.slot(SPILL_RCX), self.slot(SPILL_RDX), self.slot(SPILL_JMP));
        let ibl_target = self.word(self.env.ctx + OFF_IBL_TARGET);
        let (mode, ctx, exit_stub) = (self.mode, self.env.ctx, self.env.exit_stub);
        let r = self.regs();
        self.op(pc, R_ALL, |a| {
            let mut hit = a.create_label();
            // Entry for the low 16 bits of the target: 16 bytes of (-guest_pc, host).
            a.movzx(r.a32, dx).unwrap();
            if mode == Mode::X64 {
                a.lea(r.a, qword_ptr(r.a + r.a)).unwrap();
                a.lea(r.a, qword_ptr(r.a * 8 + table)).unwrap();
                a.mov(r.c, qword_ptr(r.a)).unwrap();
                a.lea(r.c, qword_ptr(r.c + r.d)).unwrap();
                a.jrcxz(hit).unwrap();
                a.mov(ibl_target, r.d).unwrap();
                a.mov(r.a, sa).unwrap();
                a.mov(r.c, sc).unwrap();
                a.mov(r.d, sd).unwrap();
            } else {
                a.lea(r.a32, dword_ptr(r.a32 + r.a32)).unwrap();
                a.lea(r.a32, dword_ptr(r.a32 * 8 + table)).unwrap();
                a.mov(r.c32, dword_ptr(r.a32)).unwrap();
                a.lea(r.c32, dword_ptr(r.c32 + r.d32)).unwrap();
                a.jecxz(hit).unwrap();
                a.mov(ibl_target, r.d32).unwrap();
                a.mov(dword_ptr((ctx + OFF_IBL_TARGET) as u32 + 4), 0).unwrap();
                a.mov(r.a32, sa).unwrap();
                a.mov(r.c32, sc).unwrap();
                a.mov(r.d32, sd).unwrap();
            }
            Self::emit_exit(a, mode, ctx, exit_stub, reason::IBL_MISS);
            a.set_label(&mut hit).unwrap();
            if mode == Mode::X64 {
                a.mov(r.a, qword_ptr(r.a + 8)).unwrap();
                a.mov(sj, r.a).unwrap();
                a.mov(r.a, sa).unwrap();
                a.mov(r.c, sc).unwrap();
                a.mov(r.d, sd).unwrap();
            } else {
                a.mov(r.a32, dword_ptr(r.a32 + 8)).unwrap();
                a.mov(sj, r.a32).unwrap();
                a.mov(r.a32, sa).unwrap();
                a.mov(r.c32, sc).unwrap();
                a.mov(r.d32, sd).unwrap();
            }
            a.jmp(sj).unwrap();
        });
    }

    /// `mov (r/e)dx, <op0>` for indirect jmp/call targets. A faulting load leaves RDX unmodified, so
    /// the recovery mask is empty.
    fn load_target(&mut self, ins: &Instruction) -> Result<(), &'static str> {
        let pc = ins.ip();
        let (code, dst, sizes): (Code, Register, &[MemorySize]) = if self.x64() {
            (Code::Mov_r64_rm64, Register::RDX, &[MemorySize::UInt64, MemorySize::QwordOffset])
        } else {
            (Code::Mov_r32_rm32, Register::EDX, &[MemorySize::UInt32, MemorySize::DwordOffset])
        };
        let i = match ins.op0_kind() {
            OpKind::Register => Instruction::with2(code, dst, ins.op0_register()).map_err(|_| "indirect branch register")?,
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
}

fn unsupported_reason(ins: &Instruction) -> Option<&'static str> {
    use Mnemonic::*;
    let seg = ins.segment_prefix();
    let has_mem = (0..ins.op_count()).any(|i| {
        matches!(
            ins.op_kind(i),
            OpKind::Memory
                | OpKind::MemorySegSI
                | OpKind::MemorySegESI
                | OpKind::MemorySegRSI
                | OpKind::MemorySegDI
                | OpKind::MemorySegEDI
                | OpKind::MemorySegRDI
        )
    });
    let fs_gs = |r: Register| r == Register::FS || r == Register::GS;
    if has_mem && (fs_gs(seg) || fs_gs(ins.memory_segment())) && ins.mnemonic() != Lea && ins.mnemonic() != Nop {
        return Some("fs:/gs: segment access (segment virtualization not implemented yet)");
    }
    for i in 0..ins.op_count() {
        if ins.op_kind(i) == OpKind::Register && ins.op_register(i).is_segment_register() {
            return Some("segment register operand");
        }
    }
    match ins.mnemonic() {
        Rdfsbase | Rdgsbase | Wrfsbase | Wrgsbase | Swapgs | Lfs | Lgs | Lss | Les | Lds => Some("segment base/selector instruction"),
        Xbegin | Xabort | Xend => Some("transactional memory"),
        Enclu | Enclv => Some("SGX"),
        _ => None,
    }
}

fn is_far(ins: &Instruction) -> bool {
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
    let mut ip = pc;
    let mut count = 0;
    // Where the block falls through to if it ends without a branch.
    let mut fallthrough: Option<u64> = None;

    while count < MAX_BLOCK_INSNS {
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
        // SAFETY: [ip, ip+len) is mapped guest memory (checked above) and host-readable.
        let bytes = unsafe { core::slice::from_raw_parts(ip as *const u8, len) };
        let mut dec = Decoder::with_ip(mode.bitness(), bytes, ip, DecoderOptions::NONE);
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
        count += 1;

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
        if is_far(&ins) {
            em.site(ip, SiteKind::Far { ins });
            break;
        }

        use Mnemonic::*;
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

        match ins.flow_control() {
            FlowControl::Next => {
                em.op(ip, 0, |a| a.add_instruction(ins).unwrap());
                ip = next;
                if next >= page_end {
                    fallthrough = Some(next); // don't run past the page we validated
                    break;
                }
                if count == MAX_BLOCK_INSNS {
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
                    em.metas.push(Meta { guest_pc: ip, restore: 0 });
                    em.link(ip, next, None);
                    em.a.set_label(&mut taken).unwrap();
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
                em.spill3(ip);
                if let Err(r) = em.load_target(&ins) {
                    em.exit_site(ip, Exit::Unsupported { pc: ip, reason: r }, ip);
                    break;
                }
                if ins.flow_control() == FlowControl::IndirectCall {
                    // A faulting push leaves the target in RDX: restore it.
                    em.push_return(ip, next, R_RDX);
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
                em.spill3(ip);
                let x64 = em.x64();
                em.op(ip, 0, |a| if x64 { a.pop(rdx).unwrap() } else { a.pop(edx).unwrap() });
                if ins.op_count() == 1 {
                    let n = ins.immediate16() as i32;
                    em.op(ip, R_RDX, |a| if x64 { a.lea(rsp, qword_ptr(rsp + n)).unwrap() } else { a.lea(esp, dword_ptr(esp + n)).unwrap() });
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
    finish(em, host_ip, count)
}

fn finish(mut em: Em, host_ip: u64, guest_insns: usize) -> Result<Output, Exit> {
    let (mode, ctx, exit_stub) = (em.mode, em.env.ctx, em.env.exit_stub);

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

    let res = em
        .a
        .assemble_options(host_ip, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS)
        .map_err(|e| {
            if cfg!(debug_assertions) { eprintln!("umi: block encoding failed: {e}"); }
            Exit::Unsupported { pc: 0, reason: "block encoding failed" }
        })?;
    let mut code = res.inner.code_buffer.clone();
    let offsets = res.inner.new_instruction_offsets.clone();
    debug_assert_eq!(offsets.len(), em.metas.len());

    let mut sites: Vec<(usize, Site)> = Vec::new();
    for (at, stub, kind, id) in &links {
        let at_ip = res.label_ip(at).unwrap();
        let stub_ip = res.label_ip(stub).unwrap();
        let off = (at_ip - host_ip) as usize;
        let len = if code[off] == 0xE9 { 5 } else { 6 };
        let rel = (stub_ip as i64 - (at_ip as i64 + len as i64)) as i32;
        code[off + len - 4..off + len].copy_from_slice(&rel.to_le_bytes());
        sites.push((*id, Site { kind: *kind, patch: (off + len - 4) as u64, mode }));
    }
    for (kind, id) in &em.exits {
        sites.push((*id, Site { kind: *kind, patch: 0, mode }));
    }
    sites.sort_by_key(|s| s.0);
    debug_assert!(sites.iter().enumerate().all(|(i, s)| s.0 == em.env.first_site + i));
    Ok(Output { code, offsets, metas: em.metas, sites: sites.into_iter().map(|s| s.1).collect(), guest_insns })
}
