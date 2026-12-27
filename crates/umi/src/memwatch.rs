//! Memory watches (`Vcpu::set_memory_watch`): which data accesses an instruction makes, and the
//! watched-instruction step that reports them (ARCHITECTURE §12).
//!
//! A watched instruction runs natively and alone (peers quiesced under the engine's memory-watch
//! epoch). Its accesses are planned beforehand in architectural order from the CPU state; reads
//! are captured before it runs and writes after, and a read that an earlier write of the same
//! instruction overlaps sees that write's bytes. REP string instructions run one iteration per
//! step; REP, gather and scatter report the elements that completed before a fault.

use super::*;
use crate::translate;
use iced_x86::{Instruction, Mnemonic, OpAccess, OpKind, Register};

/// Events reported per `Exit::Memory` before a long REP instruction is reported in parts.
const REP_EVENTS_PER_EXIT: usize = 4096;
/// REP iterations run under one hold of the epoch: then (without events yet) the instruction is
/// watched again from its address, letting the other vCPUs run.
const REP_ITERATIONS_PER_HOLD: u32 = 4096;

/// A data access an instruction makes.
#[derive(Clone, Debug)]
pub(super) struct Planned {
    kind: MemAccess,
    addr: u64,
    size: usize,
    /// The access certainly happens if the instruction completes (else: a conservative region,
    /// reported only if it can be captured).
    exact: bool,
    /// The gather/scatter lane it belongs to.
    lane: Option<u32>,
    /// The bytes it writes, if known before the instruction runs (scatter elements).
    value: Option<Vec<u8>>,
}

impl Planned {
    fn new(kind: MemAccess, addr: u64, size: usize) -> Planned {
        Planned { kind, addr, size, exact: true, lane: None, value: None }
    }
}

/// Which lanes of a gather or scatter are still pending (the hardware clears a lane's mask bit
/// once its element is done).
#[derive(Clone, Copy)]
pub(super) enum Lanes {
    /// Sign bits of `elem`-byte elements of a vector register (AVX2 gathers).
    Vector { reg: Register, elem: usize, count: usize },
    /// An opmask register (AVX-512 gathers and scatters).
    Mask { k: Register, count: usize },
}

pub(super) struct MemStep {
    pub(super) pc: u64,
    pub(super) mode: Mode,
    pub(super) ins: Instruction,
    pub(super) cont: usize,
    /// The instruction's block was reported to a basic-block hook.
    pub(super) reported: bool,
    /// The current step's accesses, in order, and the pre-step bytes of its watched reads.
    plan: Vec<Planned>,
    pre: Vec<Option<Vec<u8>>>,
    lanes: Option<(Lanes, u64)>,
    /// Events of completed REP iterations (reported even if a later iteration faults).
    committed: usize,
    /// REP iterations done under this hold of the epoch.
    iterations: u32,
    /// Held until the step is over (also on unwinding).
    _epoch: EpochGuard,
}

#[derive(Clone, Copy)]
pub(super) struct MemResume {
    pub(super) pc: u64,
    /// The mode after the instruction (a far transfer may change it).
    pub(super) mode: Mode,
    pub(super) next: u64,
    pub(super) cont: usize,
    pub(super) reported: bool,
}

#[derive(Clone, Copy)]
pub(super) struct MemRetry {
    pub(super) pc: u64,
    pub(super) mode: Mode,
    pub(super) cont: usize,
    pub(super) reported: bool,
    pub(super) skip_mem: bool,
}

/// What the dispatcher does after a `MemWatch` site or a step.
pub(super) enum MemNext {
    /// Run the step (or the next REP iteration, or the unwatched instruction) from `rip`.
    Continue(Option<Temp>),
    Exit(Exit),
}

/// Offset, size and 64-byte alignment (compacted format) of XSAVE state components (CPUID 0xD).
fn xsave_components() -> &'static [(u64, u64, bool); 64] {
    static TABLE: std::sync::OnceLock<[(u64, u64, bool); 64]> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut t = [(0u64, 0u64, false); 64];
        t[0] = (0, 160, false);
        t[1] = (160, 256, false);
        for (i, c) in t.iter_mut().enumerate().skip(2) {
            let r = core::arch::x86_64::__cpuid_count(0xD, i as u32);
            *c = (u64::from(r.ebx), u64::from(r.eax), r.ecx & 2 != 0);
        }
        t
    })
}

fn rep(ins: &Instruction) -> bool {
    ins.is_string_instruction() && (ins.has_rep_prefix() || ins.has_repe_prefix() || ins.has_repne_prefix())
}

impl Vcpu {
    /// Watch data accesses of `kind` that overlap any of `ranges` (`[start, end)`; empty ones never
    /// match): the instruction that makes one completes, then `Exit::Memory` reports it with every
    /// watched access it made (`memory_events`). Replaces the ranges of that kind. Only turning
    /// watching on or off as a whole changes the translations.
    pub fn set_memory_watch(&mut self, kind: MemAccess, ranges: &[(u64, u64)]) {
        let ranges = ranges.iter().copied().filter(|&(s, e)| s < e);
        let watch = &mut self.watch[kind as usize];
        if watch.iter().copied().eq(ranges.clone()) {
            return;
        }
        watch.clear();
        watch.extend(ranges);
        let on = self.watch.iter().any(|w| !w.is_empty());
        let ranges: Vec<(u64, u64)> = self.watch.iter().flatten().copied().collect();
        let c = self.ctx_mut();
        c.watch_all = 0;
        c.watch_pages.fill(WATCH_EMPTY);
        let mut pages = 0u64;
        'ranges: for &(s, e) in &ranges {
            let (first, last) = (s >> 12, (e - 1) >> 12);
            pages += last - first + 1;
            if pages > WATCH_PAGES as u64 {
                c.watch_all = 1;
                break 'ranges;
            }
            for page in first..=last {
                let slot = &mut c.watch_pages[page as usize & (WATCH_PAGES - 1)];
                *slot = if *slot == WATCH_EMPTY || *slot == page { page } else { WATCH_COLLISION };
            }
        }
        if self.policy.mem_watch != on {
            self.set_policy(|p| p.mem_watch = on);
        }
    }

    /// The watched accesses of the instruction the last `Exit::Memory` reported, in order.
    pub fn memory_events(&self) -> impl Iterator<Item = MemEvent<'_>> {
        self.mem_events.iter().map(|&(kind, addr, size, off)| MemEvent { kind, addr, size, data: &self.mem_data[off..off + size] })
    }

    fn watched(&self, kind: MemAccess, addr: u64, size: usize) -> bool {
        let end = addr.saturating_add(size as u64);
        self.watch[kind as usize].iter().any(|&(s, e)| addr < e && s < end)
    }

    fn addr_mask(&self, a: u64) -> u64 {
        if self.mode == Mode::X86 {
            a & 0xFFFF_FFFF
        } else {
            a
        }
    }

    // ---- Guest register state ------------------------------------------------------------------

    fn watch_reg(&self, r: Register) -> Option<u64> {
        let st = self.state();
        Some(match r {
            Register::None | Register::RIP | Register::EIP | Register::ES | Register::CS | Register::SS | Register::DS => 0,
            Register::FS => st.fs_base,
            Register::GS => st.gs_base,
            _ if r.is_gpr() => {
                let v = st.gpr[r.full_register().number()];
                match r.size() {
                    1 if matches!(r, Register::AH | Register::CH | Register::DH | Register::BH) => (v >> 8) & 0xFF,
                    1 => v & 0xFF,
                    2 => v & 0xFFFF,
                    4 => v & 0xFFFF_FFFF,
                    _ => v,
                }
            }
            _ => return None,
        })
    }

    /// The guest value of a vector, MMX or opmask register (from the saved extended state; a
    /// component in its initial state is zero).
    pub(super) fn vreg(&self, r: Register) -> Vec<u8> {
        let x = &self.ctx().xsave.0;
        let bv = u64::from_le_bytes(x[512..520].try_into().unwrap());
        let comp = xsave_components();
        let take = |out: &mut [u8], bit: u32, off: u64| {
            if bv & (1 << bit) != 0 {
                let off = off as usize;
                out.copy_from_slice(&x[off..off + out.len()]);
            }
        };
        let mut out = vec![0u8; r.size()];
        if r.is_k() {
            take(&mut out, 5, comp[5].0 + 8 * r.number() as u64);
        } else if r.is_mm() {
            take(&mut out, 0, 32 + 16 * r.number() as u64);
        } else {
            let n = r.number() as u64;
            if n >= 16 {
                take(&mut out, 7, comp[7].0 + 64 * (n - 16));
            } else {
                take(&mut out[..16], 1, 160 + 16 * n);
                if out.len() >= 32 {
                    take(&mut out[16..32], 2, comp[2].0 + 16 * n);
                }
                if out.len() == 64 {
                    take(&mut out[32..64], 6, comp[6].0 + 32 * n);
                }
            }
        }
        out
    }

    fn lane_bits(&self, lanes: Lanes) -> u64 {
        match lanes {
            Lanes::Mask { k, count } => {
                let v = u64::from_le_bytes(self.vreg(k)[..8].try_into().unwrap());
                v & low_bits(count)
            }
            Lanes::Vector { reg, elem, count } => {
                let v = self.vreg(reg);
                (0..count).filter(|&i| v[i * elem + elem - 1] & 0x80 != 0).fold(0, |m, i| m | 1 << i)
            }
        }
    }

    // ---- Planning ------------------------------------------------------------------------------

    /// The data accesses `ins` makes from the current state, in architectural order, and its
    /// lanes if it can complete partially. `Err`: it can't be watched (a reason).
    fn plan(&self, ins: &Instruction) -> Result<(Vec<Planned>, Option<Lanes>), &'static str> {
        use Mnemonic::*;
        if let Some(reason) = translate::mem_watch_exclusion(ins) {
            return Err(reason);
        }
        let used = translate::data_accesses(ins);
        if used.is_empty() {
            return Ok((Vec::new(), None));
        }
        if rep(ins) && self.rep_count(ins) == 0 {
            return Ok((Vec::new(), None));
        }
        match ins.mnemonic() {
            Enter => return Ok((self.plan_enter(ins), None)),
            Xsave | Xsave64 | Xsaveopt | Xsaveopt64 | Xsavec | Xsavec64 | Xsaves | Xsaves64 | Xrstor | Xrstor64 | Xrstors | Xrstors64 => {
                return Ok((self.plan_xsave(ins), None));
            }
            Maskmovq | Maskmovdqu | Vmaskmovdqu => return Ok((self.plan_maskmov(ins, &used), None)),
            Vmaskmovps | Vmaskmovpd | Vpmaskmovd | Vpmaskmovq => return Ok((self.plan_vmaskmov(ins), None)),
            _ => {}
        }
        if ins.is_vsib() {
            return self.plan_vsib(ins);
        }
        if ins.op_mask() != Register::None {
            return self.plan_masked(ins).map(|p| (p, None));
        }
        Ok((self.iced_footprint(ins, &used)?, None))
    }

    /// The accesses iced reports, at their full size (reads before writes).
    fn iced_footprint(&self, ins: &Instruction, used: &[iced_x86::UsedMemory]) -> Result<Vec<Planned>, &'static str> {
        let mut out = Vec::new();
        for m in used {
            let mut size = m.memory_size().size();
            if size == 0 && ins.is_string_instruction() {
                size = ins.memory_size().size(); // iced leaves a REP element's size unknown
            }
            if size == 0 {
                return Err("memory watch: an access of a size it can't tell");
            }
            // (iced already addresses `pop [rsp+x]` with the stack pointer after the pop.)
            let addr = m.virtual_address(0, |r, _, _| self.watch_reg(r)).ok_or("memory watch: an address it can't compute")?;
            let addr = self.addr_mask(addr);
            match m.access() {
                OpAccess::Read | OpAccess::CondRead => out.push(Planned::new(MemAccess::Read, addr, size)),
                OpAccess::Write | OpAccess::CondWrite => out.push(Planned::new(MemAccess::Write, addr, size)),
                OpAccess::ReadWrite | OpAccess::ReadCondWrite => {
                    out.push(Planned::new(MemAccess::Read, addr, size));
                    out.push(Planned::new(MemAccess::Write, addr, size));
                }
                _ => {}
            }
        }
        // iced lists implicit stack accesses after explicit operands; order reads before the
        // writes of the same instruction except where the architecture says otherwise (ENTER is
        // planned separately).
        out.sort_by_key(|p| p.kind == MemAccess::Write);
        Ok(out)
    }

    /// An instruction the planner refuses may still run unwatched: when iced's footprint for it (a
    /// masked operand whole, a broadcast element) is known and overlaps no watched range.
    fn may_touch_watched(&self, ins: &Instruction) -> bool {
        match self.iced_footprint(ins, &translate::data_accesses(ins)) {
            Ok(plan) => plan.iter().any(|p| self.watched(p.kind, p.addr, p.size)),
            Err(_) => true,
        }
    }

    fn rep_count(&self, ins: &Instruction) -> u64 {
        let wide = (0..ins.op_count()).any(|i| matches!(ins.op_kind(i), OpKind::MemorySegRSI | OpKind::MemorySegRDI | OpKind::MemoryESRDI));
        let narrow = (0..ins.op_count()).any(|i| matches!(ins.op_kind(i), OpKind::MemorySegSI | OpKind::MemorySegDI | OpKind::MemoryESDI));
        let rcx = self.state().gpr[reg::RCX];
        if wide {
            rcx
        } else if narrow {
            rcx & 0xFFFF
        } else {
            rcx & 0xFFFF_FFFF
        }
    }

    /// ENTER: push the frame pointer, copy `level - 1` outer frame pointers, push the new frame
    /// pointer, in that order (a copy can read what the first push wrote).
    fn plan_enter(&self, ins: &Instruction) -> Vec<Planned> {
        let os: u64 = match ins.code() {
            iced_x86::Code::Enterw_imm16_imm8 => 2,
            iced_x86::Code::Enterd_imm16_imm8 => 4,
            _ => 8,
        };
        let level = u64::from(ins.immediate8_2nd() & 31);
        let (sp, bp) = (self.state().gpr[reg::RSP], self.state().gpr[reg::RBP]);
        let m = |a: u64| self.addr_mask(a);
        let mut out = vec![Planned::new(MemAccess::Write, m(sp.wrapping_sub(os)), os as usize)];
        if level > 0 {
            for i in 1..level {
                out.push(Planned::new(MemAccess::Read, m(bp.wrapping_sub(i * os)), os as usize));
                out.push(Planned::new(MemAccess::Write, m(sp.wrapping_sub((i + 1) * os)), os as usize));
            }
            out.push(Planned::new(MemAccess::Write, m(sp.wrapping_sub((level + 1) * os)), os as usize));
        }
        out
    }

    /// XSAVE family: the requested-feature regions in the instruction's layout (standard or
    /// compacted), plus the header. Conservative: XSAVEOPT may skip unmodified components, and the
    /// legacy region is reported whole.
    fn plan_xsave(&self, ins: &Instruction) -> Vec<Planned> {
        use Mnemonic::*;
        let Some(base) = ins.virtual_address(0, 0, |r, _, _| self.watch_reg(r)).map(|a| self.addr_mask(a)) else { return Vec::new() };
        let st = self.state();
        let rfbm = ((st.gpr[reg::RDX] << 32) | (st.gpr[reg::RAX] & 0xFFFF_FFFF)) & self.engine.caps.xcr0;
        let restore = matches!(ins.mnemonic(), Xrstor | Xrstor64 | Xrstors | Xrstors64);
        let kind = if restore { MemAccess::Read } else { MemAccess::Write };
        // The layout: compacted for XSAVEC/XSAVES/XRSTORS, and for XRSTOR from a compacted area.
        let xcomp = if matches!(ins.mnemonic(), Xsavec | Xsavec64 | Xsaves | Xsaves64) {
            Some(rfbm)
        } else if restore {
            let mut b = [0u8; 8];
            let compacted = self.engine.read_inner(base.wrapping_add(520), &mut b).is_ok() && u64::from_le_bytes(b) >> 63 != 0;
            (compacted || matches!(ins.mnemonic(), Xrstors | Xrstors64)).then(|| u64::from_le_bytes(b) & !(1 << 63))
        } else {
            None
        };
        let comp = xsave_components();
        let mut out = Vec::new();
        let region = |out: &mut Vec<Planned>, off: u64, size: u64| {
            out.push(Planned { exact: false, ..Planned::new(kind, self.addr_mask(base.wrapping_add(off)), size as usize) })
        };
        if rfbm & 3 != 0 {
            region(&mut out, 0, 512);
        } else if rfbm & 4 != 0 && xcomp.is_none() {
            // The standard form also saves/loads MXCSR and MXCSR_MASK for AVX state (SDM 13.7/13.8).
            region(&mut out, 24, 8);
        }
        region(&mut out, 512, 64);
        let mut next = 576u64;
        for (i, &(std_off, size, align)) in comp.iter().enumerate().take(63).skip(2) {
            let bit = 1u64 << i;
            let off = match xcomp {
                None => std_off,
                Some(xc) => {
                    if xc & bit == 0 {
                        continue;
                    }
                    if align {
                        next = (next + 63) & !63;
                    }
                    let at = next;
                    next += size;
                    at
                }
            };
            if rfbm & bit != 0 && size > 0 {
                region(&mut out, off, size);
            }
        }
        out
    }

    /// MASKMOVQ/MASKMOVDQU: the bytes at `[rDI]` whose mask byte has its sign bit set.
    fn plan_maskmov(&self, ins: &Instruction, used: &[iced_x86::UsedMemory]) -> Vec<Planned> {
        let Some(addr) = used.first().and_then(|m| m.virtual_address(0, |r, _, _| self.watch_reg(r))) else { return Vec::new() };
        // The mask is the last operand (iced lists the implicit [rDI] first).
        let mask = self.vreg(ins.op_register(ins.op_count() - 1));
        let on: Vec<bool> = mask.iter().map(|b| b & 0x80 != 0).collect();
        runs(&on, 1).map(|(at, n)| Planned::new(MemAccess::Write, self.addr_mask(addr.wrapping_add(at as u64)), n)).collect()
    }

    /// VMASKMOVPS/PD, VPMASKMOVD/Q: the elements whose mask element has its sign bit set.
    fn plan_vmaskmov(&self, ins: &Instruction) -> Vec<Planned> {
        let store = ins.op0_kind() == OpKind::Memory;
        let (mem_op, mask_reg) = if store { (0, ins.op1_register()) } else { (2, ins.op1_register()) };
        let Some(addr) = ins.virtual_address(mem_op, 0, |r, _, _| self.watch_reg(r)) else { return Vec::new() };
        let elem = ins.memory_size().element_size();
        let mask = self.vreg(mask_reg);
        let on: Vec<bool> = mask.chunks(elem).map(|e| e[elem - 1] & 0x80 != 0).collect();
        let kind = if store { MemAccess::Write } else { MemAccess::Read };
        runs(&on, elem).map(|(at, n)| Planned::new(kind, self.addr_mask(addr.wrapping_add(at as u64)), n)).collect()
    }

    /// AVX-512 masked moves (fault-suppressing): the elements of enabled lanes.
    fn plan_masked(&self, ins: &Instruction) -> Result<Vec<Planned>, &'static str> {
        use translate::MaskedMem;
        let class = translate::masked_mem(ins.code());
        if matches!(class, MaskedMem::Excluded | MaskedMem::Vsib) || ins.is_broadcast() {
            return Err("memory watch: masked vector instruction with a memory operand (only masked moves are supported)");
        }
        let (moves, broadcast, contiguous) = (class == MaskedMem::Move, class == MaskedMem::Broadcast, class == MaskedMem::Contiguous);
        let mem_op = (0..ins.op_count()).find(|&i| ins.op_kind(i) == OpKind::Memory).ok_or("memory watch: no memory operand")?;
        let addr = ins.virtual_address(mem_op, 0, |r, _, _| self.watch_reg(r)).ok_or("memory watch: an address it can't compute")?;
        let kind = if mem_op == 0 { MemAccess::Write } else { MemAccess::Read };
        let ms = ins.memory_size();
        let elem = ms.element_size().max(1);
        let mem_elems = (ms.size() / elem).max(1);
        // Lanes: elements of the vector register operand (the destination for loads).
        let vreg = (0..ins.op_count()).filter(|&i| ins.op_kind(i) == OpKind::Register).map(|i| ins.op_register(i)).find(|r| r.is_xmm() || r.is_ymm() || r.is_zmm());
        let reg_size = vreg.map_or(16, |r| r.size());
        let k = u64::from_le_bytes(self.vreg(ins.op_mask())[..8].try_into().unwrap());
        let mut on = vec![false; mem_elems];
        if contiguous {
            let lanes = reg_size / elem;
            let n = (k & low_bits(lanes)).count_ones() as usize;
            on[..n.min(mem_elems)].iter_mut().for_each(|b| *b = true);
        } else if moves && !ms.is_packed() {
            on[0] = k & 1 != 0; // scalar
        } else {
            // A lane reads (or writes) memory element `lane % mem_elems`; conversions use the
            // memory element count as lanes, broadcasts repeat the memory elements.
            let lanes = if broadcast { reg_size / elem } else { mem_elems };
            for lane in 0..lanes {
                if k >> lane & 1 != 0 {
                    on[lane % mem_elems] = true;
                }
            }
        }
        Ok(runs(&on, elem).map(|(at, n)| Planned::new(kind, self.addr_mask(addr.wrapping_add(at as u64)), n)).collect())
    }

    /// Gathers and scatters: one access per enabled lane, in lane order. Scatter data comes from
    /// the source register (a later lane may overwrite an earlier one).
    fn plan_vsib(&self, ins: &Instruction) -> Result<(Vec<Planned>, Option<Lanes>), &'static str> {
        let scatter = ins.op0_kind() == OpKind::Memory;
        let mem_op = if scatter { 0 } else { 1 };
        let data_reg = if scatter { ins.op1_register() } else { ins.op0_register() };
        let elem = ins.memory_size().element_size();
        if elem == 0 {
            return Err("memory watch: a vector element size it can't tell");
        }
        let index = ins.memory_index();
        let index_size = if ins.is_vsib64() { 8 } else { 4 };
        let count = (data_reg.size() / elem).min(index.size() / index_size);
        let lanes = if ins.op_mask() != Register::None {
            Lanes::Mask { k: ins.op_mask(), count }
        } else {
            Lanes::Vector { reg: ins.op2_register(), elem, count }
        };
        let enabled = self.lane_bits(lanes);
        let indices = self.vreg(index);
        let data = if scatter { self.vreg(data_reg) } else { Vec::new() };
        let mut out = Vec::new();
        for lane in 0..count {
            if enabled >> lane & 1 == 0 {
                continue;
            }
            let addr = ins
                .virtual_address(mem_op, lane, |r, i, size| {
                    if r == index {
                        let b = &indices[i * size..i * size + size];
                        Some(if size == 8 { u64::from_le_bytes(b.try_into().unwrap()) } else { u64::from(u32::from_le_bytes(b.try_into().unwrap())) })
                    } else {
                        self.watch_reg(r)
                    }
                })
                .ok_or("memory watch: an address it can't compute")?;
            let kind = if scatter { MemAccess::Write } else { MemAccess::Read };
            let mut p = Planned::new(kind, self.addr_mask(addr), elem);
            p.lane = Some(lane as u32);
            if scatter {
                p.value = Some(data[lane * elem..lane * elem + elem].to_vec());
            }
            out.push(p);
        }
        Ok((out, Some(lanes)))
    }

    // ---- The step ------------------------------------------------------------------------------

    /// A `MemWatch` site: run `ins` alone if it accesses watched memory (`rip` is its address and
    /// nothing from it on has run).
    pub(super) fn mem_watch(&mut self, ins: Instruction, cont: usize, reported: bool) -> MemNext {
        use Mnemonic::*;
        let (pc, mode) = (ins.ip(), self.mode);
        // XRSTOR's layout comes from the area it reads: plan it under the epoch, and always run it
        // there (memory may change between a decision and an unwatched run).
        let reads_layout = matches!(ins.mnemonic(), Xrstor | Xrstor64 | Xrstors | Xrstors64);
        let mut epoch = None;
        if reads_layout {
            epoch = Some(self.engine.epoch_acquire());
            self.engine.quiesce_peers(Arc::as_ptr(&self.shared));
        }
        let (plan, lanes) = match self.plan(&ins) {
            Ok(p) => p,
            Err(reason) if epoch.is_some() || self.may_touch_watched(&ins) => return MemNext::Exit(Exit::Unsupported { pc, reason }),
            Err(_) => (Vec::new(), None),
        };
        // A REP instruction is watched if any element of any iteration may be.
        let spans: Vec<(MemAccess, u64, u64, u64)> = plan.iter().flat_map(|p| self.spans(&ins, p).into_iter().map(move |(a, n)| (p.kind, a, n, p.size as u64))).collect();
        let hit = spans.iter().any(|&(k, a, n, _)| self.watched(k, a, n.min(usize::MAX as u64) as usize));
        if !hit && epoch.is_none() {
            // Nothing watched: run it and the rest of its block.
            self.mem_retry = Some(MemRetry { pc, mode, cont, reported, skip_mem: true });
            return MemNext::Continue(None);
        }
        let epoch = epoch.unwrap_or_else(|| {
            let e = self.engine.epoch_acquire();
            self.engine.quiesce_peers(Arc::as_ptr(&self.shared));
            e
        });
        // Every watched byte any iteration may touch must be capturable (guest-mapped): refuse
        // host memory before the first iteration runs. Conservative for REPE/REPNE, which may stop
        // before reaching it.
        if rep(&ins) && spans.iter().any(|&(k, a, n, size)| self.host_watched(k, a, n, size)) {
            return MemNext::Exit(Exit::Unsupported { pc, reason: "memory watch: a watched access to host memory outside guest mappings" });
        }
        let step = MemStep { pc, mode, ins, cont, reported, plan: Vec::new(), pre: Vec::new(), lanes: None, committed: 0, iterations: 0, _epoch: epoch };
        self.mem_step = Some(step);
        if let Err(e) = self.arm(plan, lanes) {
            self.mem_step = None;
            return MemNext::Exit(e);
        }
        MemNext::Continue(Some(step_temp()))
    }

    /// The linear ranges an access covers over all remaining iterations of a REP instruction
    /// (its index register wraps at the address size), else the access itself. (String
    /// instructions with an FS or GS override aren't translated: their segments are flat.)
    fn spans(&self, ins: &Instruction, p: &Planned) -> Vec<(u64, u64)> {
        if !rep(ins) {
            return vec![(p.addr, p.size as u64)];
        }
        let narrow = (0..ins.op_count()).any(|i| matches!(ins.op_kind(i), OpKind::MemorySegSI | OpKind::MemorySegDI | OpKind::MemoryESDI));
        let wide = (0..ins.op_count()).any(|i| matches!(ins.op_kind(i), OpKind::MemorySegRSI | OpKind::MemorySegRDI | OpKind::MemoryESRDI));
        let space: u128 = if narrow {
            1 << 16
        } else if wide {
            1 << 64
        } else {
            1 << 32
        };
        rep_spans(p.addr, p.size as u64, self.rep_count(ins), space, self.state().rflags & 0x400 != 0)
    }

    /// Whether an access of `size` bytes within `[addr, addr+len)` that touches a watched byte
    /// of `kind` may also touch host memory outside guest mappings (any byte of such an access
    /// must be capturable).
    fn host_watched(&self, kind: MemAccess, addr: u64, len: u64, size: u64) -> bool {
        let end = addr.saturating_add(len);
        self.watch[kind as usize].iter().any(|&(s, e)| {
            let (lo, hi) = (s.max(addr), e.min(end));
            if lo >= hi {
                return false;
            }
            // Expand to exactly the REP elements containing watched bytes, not into their
            // unwatched neighbours.
            let lo = addr + (lo - addr) / size * size;
            let hi = addr.saturating_add((hi - addr).div_ceil(size).saturating_mul(size)).min(end);
            self.engine.host_only(lo, hi - lo)
        })
    }

    /// Set up the next step of the watched instruction: check and pre-capture its accesses.
    fn arm(&mut self, plan: Vec<Planned>, lanes: Option<Lanes>) -> Result<(), Exit> {
        let pc = self.mem_step.as_ref().unwrap().pc;
        // Every byte of a watched access is either in guest mappings (always capturable) or not
        // host memory at all (the instruction faults). Host memory outside guest mappings can't
        // be captured: refuse it before anything runs.
        if plan.iter().any(|p| self.host_watched(p.kind, p.addr, p.size as u64, p.size as u64)) {
            return Err(Exit::Unsupported { pc, reason: "memory watch: a watched access to host memory outside guest mappings" });
        }
        self.stats.mem_steps += 1;
        let pre = plan
            .iter()
            .map(|p| {
                (p.kind == MemAccess::Read && self.watched(p.kind, p.addr, p.size)).then(|| {
                    let mut b = vec![0u8; p.size];
                    self.engine.read_inner(p.addr, &mut b).ok().map(|_| b)
                })?
            })
            .collect();
        let lanes = lanes.map(|l| (l, self.lane_bits(l)));
        let step = self.mem_step.as_mut().unwrap();
        step.plan = plan;
        step.pre = pre;
        step.lanes = lanes;
        Ok(())
    }

    /// Append the events of the current step's watched accesses (`done`: the lanes that completed;
    /// `None`: all of them).
    fn commit(&mut self, done: Option<u64>) {
        let step = self.mem_step.take().expect("a memory step");
        for (i, p) in step.plan.iter().enumerate() {
            if !self.watched(p.kind, p.addr, p.size) || p.lane.is_some_and(|l| done.is_some_and(|d| d >> l & 1 == 0)) {
                continue;
            }
            let off = self.mem_data.len();
            self.mem_data.resize(off + p.size, 0);
            let ok = match (p.kind, &p.value) {
                (MemAccess::Write, Some(v)) => {
                    self.mem_data[off..].copy_from_slice(v);
                    true
                }
                (MemAccess::Write, None) => self.engine.read_inner(p.addr, &mut self.mem_data[off..]).is_ok(),
                (MemAccess::Read, _) => match &step.pre[i] {
                    Some(b) => {
                        self.mem_data[off..].copy_from_slice(b);
                        // What an earlier write of the same instruction put there.
                        for w in step.plan[..i].iter().filter(|w| w.kind == MemAccess::Write) {
                            let (lo, hi) = (p.addr.max(w.addr), (p.addr + p.size as u64).min(w.addr + w.size as u64));
                            if lo < hi {
                                let at = off + (lo - p.addr) as usize;
                                let ok = self.engine.read_inner(lo, &mut self.mem_data[at..at + (hi - lo) as usize]).is_ok();
                                assert!(ok, "umi: a watched read's bytes could not be captured");
                            }
                        }
                        true
                    }
                    None => false,
                },
            };
            if ok {
                self.mem_events.push((p.kind, p.addr, p.size, off));
            } else {
                self.mem_data.truncate(off);
                // Watched bytes outside guest mappings were refused before the step, and the
                // mappings couldn't change during it: a completed access is always capturable.
                // (Conservative regions of a state save may not have been accessed.)
                assert!(!p.exact, "umi: a completed watched access could not be captured");
            }
        }
        self.mem_step = Some(step);
    }

    /// The watched instruction left its step with `rip` after it (or at it for another REP
    /// iteration). `tf`: its single-step trap is owed.
    pub(super) fn mem_step_done(&mut self, tf: bool) -> MemNext {
        let step = self.mem_step.as_ref().expect("a memory step");
        let (pc, mode, ins) = (step.pc, step.mode, step.ins);
        if rep(&ins) && (self.state().rip, self.mode) == (pc, mode) {
            // One REP iteration done, more to go: charged only once the instruction completes.
            self.commit(None);
            self.refund(1);
            let step = self.mem_step.as_mut().unwrap();
            step.committed = self.mem_events.len();
            step.iterations += 1;
            let held = step.iterations >= REP_ITERATIONS_PER_HOLD;
            let (cont, reported) = (step.cont, step.reported);
            let stop = self.shared_stop_pending();
            if tf || stop || self.mem_events.len() >= REP_EVENTS_PER_EXIT || (held && !self.mem_events.is_empty()) {
                return MemNext::Exit(self.finish(tf, true));
            }
            if held {
                // Nothing to report yet: leave the epoch and watch the rest anew (its hooks
                // already fired).
                self.mem_step = None;
                return MemNext::Continue(Some(Temp { skip_hook: true, skip_block_hook: reported, ..Temp::new(cont + 1) }));
            }
            let (plan, lanes) = self.plan(&ins).unwrap_or_default();
            return match self.arm(plan, lanes) {
                Ok(()) => MemNext::Continue(Some(step_temp())),
                Err(e) => {
                    // Not watchable any more (unreachable in practice): report what completed.
                    if self.mem_events.is_empty() {
                        self.mem_step = None;
                        MemNext::Exit(e)
                    } else {
                        MemNext::Exit(self.finish(false, true))
                    }
                }
            };
        }
        self.commit(None);
        if self.mem_events.is_empty() {
            return self.finish_silently(tf);
        }
        MemNext::Exit(self.finish(tf, false))
    }

    /// The watched instruction completed without a watched access: no report, continue after it.
    fn finish_silently(&mut self, tf: bool) -> MemNext {
        let step = self.mem_step.take().expect("a memory step");
        let (pc, cont, reported) = (step.pc, step.cont, step.reported);
        drop(step);
        if tf {
            return MemNext::Exit(Exit::SingleStep { pc, next: self.state().rip });
        }
        MemNext::Continue((cont > 0).then(|| Temp { skip_block_hook: reported, ..Temp::new(cont) }))
    }

    fn shared_stop_pending(&self) -> bool {
        self.stop_flag().load(Ordering::Acquire) != 0
    }

    /// Report the events and leave the epoch. `partial`: the instruction didn't complete; the next
    /// run continues it at `pc`.
    fn finish(&mut self, tf: bool, partial: bool) -> Exit {
        let step = self.mem_step.take().expect("a memory step");
        let (pc, cont, reported) = (step.pc, step.cont, step.reported);
        drop(step); // leaves the epoch
        let next = if partial { pc } else { self.state().rip };
        self.stats.mem_events += self.mem_events.len() as u64;
        self.state_mut().rip = pc;
        self.mem_resume = Some(MemResume { pc, mode: self.mode, next, cont, reported });
        if tf {
            self.pending_exits.push_back(Exit::SingleStep { pc, next });
        }
        Exit::Memory { pc, next }
    }

    /// `run` is returning `exit` with a watched instruction still pending: report what completed
    /// (REP iterations, gather/scatter lanes) instead, or drop it.
    pub(super) fn mem_step_abandoned(&mut self, exit: Exit) -> Exit {
        let Some(step) = self.mem_step.as_ref() else { return exit };
        let (pc, cont, reported, mode, committed, lanes) = (step.pc, step.cont, step.reported, step.mode, step.committed, step.lanes);
        match exit {
            // A dispatcher-emulated instruction completed under single-step.
            Exit::SingleStep { pc: p, .. } if p == pc => {
                self.commit(None);
                if self.mem_events.is_empty() {
                    self.mem_step = None;
                    return exit;
                }
                return self.finish(true, false);
            }
            // An FS/GS load completed: report the access, then the segment load, then the trap.
            Exit::SegmentLoad { pc: p, next, .. } if p == pc => {
                let tf = self.state().rflags & 0x100 != 0;
                self.commit(None);
                if self.mem_events.is_empty() {
                    self.mem_step = None;
                    return exit;
                }
                let memory = self.finish(false, false);
                self.pending_exits.push_back(exit);
                if tf {
                    self.pending_exits.push_back(Exit::SingleStep { pc, next });
                }
                return memory;
            }
            Exit::Fault { pc: p, .. } if p == pc => {
                if let Some((lanes, before)) = lanes {
                    let done = before & !self.lane_bits(lanes);
                    if done != 0 {
                        self.mem_events.truncate(committed);
                        self.commit(Some(done));
                        return self.finish(false, true);
                    }
                }
                if committed > 0 {
                    self.mem_events.truncate(committed);
                    return self.finish(false, true);
                }
            }
            _ => {}
        }
        self.mem_step = None;
        self.mem_events.clear();
        self.mem_data.clear();
        if matches!(exit, Exit::Stopped) {
            self.mem_retry = Some(MemRetry { pc, mode, cont, reported, skip_mem: false });
        }
        exit
    }
}

/// The linear ranges `count` `size`-byte elements cover, starting at `addr` and stepping up or
/// `down`. Element starts wrap at the index `space`; each element's bytes are contiguous, so one
/// starting just below the wrap runs past it (bytes past 2^64 aren't represented).
fn rep_spans(addr: u64, size: u64, count: u64, space: u128, down: bool) -> Vec<(u64, u64)> {
    let size = u128::from(size);
    let n = u128::from(count) * size;
    let spans = if n >= space {
        // Every start with the first one's residue: one whole index cycle from it.
        vec![(u128::from(addr) % size, space)]
    } else {
        let start = if down { (u128::from(addr) + space - (n - size) % space) % space } else { u128::from(addr) % space };
        // The elements that start below the wrap, then the rest from the bottom of the index.
        let below = (space - start).div_ceil(size).min(u128::from(count)) * size;
        let mut spans = vec![(start, below)];
        if below < n {
            spans.push((start + below - space, n - below));
        }
        spans
    };
    // Bytes past 2^64 aren't represented, and 2^64 bytes don't fit one length.
    spans
        .into_iter()
        .map(|(a, len)| (a, len.min((1 << 64) - a)))
        .flat_map(|(a, len)| {
            if len > u128::from(u64::MAX) {
                vec![(a as u64, (len / 2) as u64), ((a + len / 2) as u64, (len - len / 2) as u64)]
            } else {
                vec![(a as u64, len as u64)]
            }
        })
        .collect()
}

/// The one-instruction step of a watched instruction.
pub(super) fn step_temp() -> Temp {
    Temp { skip_hook: true, skip_block_hook: true, skip_mem: true, step: true, ..Temp::new(1) }
}

fn low_bits(n: usize) -> u64 {
    if n >= 64 {
        u64::MAX
    } else {
        (1 << n) - 1
    }
}

/// Runs of enabled `elem`-byte elements: (byte offset, byte length).
fn runs(on: &[bool], elem: usize) -> impl Iterator<Item = (usize, usize)> + '_ {
    let mut i = 0;
    core::iter::from_fn(move || {
        while i < on.len() && !on[i] {
            i += 1;
        }
        if i == on.len() {
            return None;
        }
        let start = i;
        while i < on.len() && on[i] {
            i += 1;
        }
        Some((start * elem, (i - start) * elem))
    })
}

#[cfg(test)]
mod tests {
    use super::rep_spans;

    #[test]
    fn rep_spans_wrap_at_the_address_size() {
        // Ascending through the top of a 16-bit index.
        assert_eq!(rep_spans(0xFFF0, 1, 0x20, 1 << 16, false), vec![(0xFFF0, 0x10), (0, 0x10)]);
        // Descending from the bottom of a 32-bit index.
        assert_eq!(rep_spans(0x8, 4, 4, 1 << 32, true), vec![(0xFFFF_FFFC, 4), (0, 0xC)]);
        assert_eq!(rep_spans(0x100, 8, 4, 1 << 32, true), vec![(0xE8, 0x20)]);
        // Counts covering the whole index space, its last byte included.
        let covers = |spans: Vec<(u64, u64)>, byte: u64| spans.iter().any(|&(a, n)| byte >= a && byte - a < n);
        assert_eq!(rep_spans(5, 2, 0x1_0000, 1 << 16, false), vec![(1, 0x1_0000)]);
        assert_eq!(rep_spans(6, 4, 0x1_0000, 1 << 16, true), vec![(2, 0x1_0000)]);
        assert_eq!(rep_spans(1, 2, 1 << 31, 1 << 32, false), vec![(1, 1 << 32)]);
        assert_eq!(rep_spans(0, 8, 1 << 61, 1 << 64, false), vec![(0, 1 << 63), (1 << 63, 1 << 63)]);
        assert!(covers(rep_spans(5, 2, 0x1_0000, 1 << 16, false), 0xFFFF));
        assert!(covers(rep_spans(7, 4, 1 << 30, 1 << 32, true), 0xFFFF_FFFF));
        assert!(covers(rep_spans(0, 8, 1 << 61, 1 << 64, false), u64::MAX));
        assert_eq!(rep_spans(u64::MAX - 1, 1, 4, 1 << 64, false), vec![(u64::MAX - 1, 2), (0, 2)]);
        // An element starting one byte below the top of the index stays contiguous past it (16-bit
        // addressing under a flat segment); only the next element's start wraps.
        assert_eq!(rep_spans(0xFFFF, 2, 1, 1 << 16, false), vec![(0xFFFF, 2)]);
        assert_eq!(rep_spans(0xFFFF, 2, 3, 1 << 16, false), vec![(0xFFFF, 2), (1, 4)]);
        assert_eq!(rep_spans(0x1, 2, 2, 1 << 16, true), vec![(0xFFFF, 2), (1, 2)]);
        assert_eq!(rep_spans(0xFFFF_FFFE, 4, 2, 1 << 32, false), vec![(0xFFFF_FFFE, 4), (2, 4)]);
        assert!(covers(rep_spans(1, 2, 0x1_0000, 1 << 16, false), 0x1_0000));
        // A 32-bit index's element stays contiguous past 2^32; at 2^64 its high bytes are dropped,
        // and later elements still restart at the bottom.
        assert_eq!(rep_spans(0xFFFF_FFFF, 2, 1, 1 << 32, false), vec![(0xFFFF_FFFF, 2)]);
        assert_eq!(rep_spans(u64::MAX, 2, 2, 1 << 64, false), vec![(u64::MAX, 1), (1, 2)]);
        assert_eq!(rep_spans(3, 4, 1 << 62, 1 << 64, false), vec![(3, u64::MAX - 2)]);
    }
}
