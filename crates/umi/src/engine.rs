//! Engine (guest memory, shared) and Vcpu (context, code cache, run loop).
//!
//! M1 scope: one code cache per vCPU (context strategy C2 embeds the vCPU's context address in its
//! translations, ARCHITECTURE §6), x64 guests. Any change to executable guest memory through the
//! Engine bumps a generation counter, and each vCPU flushes its whole cache when it notices.
//! Writes the Engine can't see (guest stores, host aliases) aren't detected yet (SMC comes later).

use crate::context::*;
use crate::host::memory::{self, Bump, LowRegion, MemError};
use crate::host::veh;
use crate::state::*;
use crate::stubs::{self, Stubs};
use crate::translate::{self, Block, Env, Site, SiteKind};
use iced_x86::code_asm::{CodeAssembler, CodeLabel};
use iced_x86::BlockEncoderOptions;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

#[derive(Debug)]
pub enum Error {
    /// The range overlaps an existing guest or host mapping.
    Occupied,
    /// No mapping covers the range.
    NotMapped,
    Host(MemError),
    /// The host lacks a feature Umi needs.
    UnsupportedHost(&'static str),
}

impl From<MemError> for Error {
    fn from(e: MemError) -> Self {
        Error::Host(e)
    }
}

const PAGE: u64 = 0x1000;

#[derive(Clone, Copy)]
struct Mapping {
    size: u64,
    prot: Prot,
}

/// Guest memory at identity addresses. Shared by all vCPUs.
pub struct Engine {
    maps: RwLock<BTreeMap<u64, Mapping>>,
    /// Bumped by every change that may invalidate translations.
    code_gen: AtomicU64,
    caps: crate::host::HostCaps,
}

impl Engine {
    pub fn new() -> Result<Arc<Engine>, Error> {
        let caps = crate::host::detect();
        if !caps.osxsave || caps.xsave_size == 0 || caps.xsave_size as usize > XSAVE_CAPACITY || !caps.xsaveopt {
            return Err(Error::UnsupportedHost("OS-enabled XSAVE/XSAVEOPT with a <= 4 KiB area is required"));
        }
        match caps.user_shadow_stack {
            Some(false) => {}
            Some(true) => return Err(Error::UnsupportedHost("user-mode CET shadow stacks are enabled for this process")),
            None => return Err(Error::UnsupportedHost("could not determine the user-mode shadow stack policy")),
        }
        veh::install();
        Ok(Arc::new(Engine { maps: RwLock::new(BTreeMap::new()), code_gen: AtomicU64::new(0), caps }))
    }

    pub fn host_caps(&self) -> &crate::host::HostCaps {
        &self.caps
    }

    /// Map zeroed guest memory at exactly `[addr, addr+size)` (page granular). Never clobbers: fails
    /// with `Occupied` if the range overlaps a guest mapping or host memory.
    pub fn map(&self, addr: u64, size: u64, prot: Prot) -> Result<(), Error> {
        assert!(addr.is_multiple_of(PAGE) && size.is_multiple_of(PAGE) && size > 0, "map: page-aligned, non-empty range required");
        let mut maps = self.maps.write().unwrap();
        if let Some((&s, m)) = maps.range(..addr + size).next_back() {
            if s + m.size > addr {
                return Err(Error::Occupied);
            }
        }
        memory::map_fixed(addr, size as usize, prot).map_err(|_| Error::Occupied)?;
        maps.insert(addr, Mapping { size, prot });
        Ok(())
    }

    /// Change the protection of an entire existing mapping.
    pub fn protect(&self, addr: u64, prot: Prot) -> Result<(), Error> {
        let mut maps = self.maps.write().unwrap();
        let m = maps.get_mut(&addr).ok_or(Error::NotMapped)?;
        memory::protect(addr, m.size as usize, prot)?;
        m.prot = prot;
        self.code_gen.fetch_add(1, Ordering::Release);
        Ok(())
    }

    pub fn unmap(&self, addr: u64) -> Result<(), Error> {
        let mut maps = self.maps.write().unwrap();
        maps.remove(&addr).ok_or(Error::NotMapped)?;
        memory::unmap(addr)?;
        self.code_gen.fetch_add(1, Ordering::Release);
        Ok(())
    }

    fn covering(&self, addr: u64, len: u64) -> Option<(u64, Mapping)> {
        let maps = self.maps.read().unwrap();
        let (&s, &m) = maps.range(..=addr).next_back()?;
        (addr + len <= s + m.size).then_some((s, m))
    }

    /// Whether `[addr, addr+len)` lies in one executable guest mapping.
    pub fn is_executable(&self, addr: u64, len: u64) -> bool {
        self.covering(addr, len).is_some_and(|(_, m)| m.prot.contains(Prot::X))
    }

    /// Write guest memory regardless of guest protection, and invalidate translations.
    pub fn write(&self, addr: u64, data: &[u8]) -> Result<(), Error> {
        let (_, m) = self.covering(addr, data.len() as u64).ok_or(Error::NotMapped)?;
        let page_lo = addr & !(PAGE - 1);
        let page_hi = (addr + data.len() as u64 + PAGE - 1) & !(PAGE - 1);
        memory::protect(page_lo, (page_hi - page_lo) as usize, Prot::RW)?;
        // SAFETY: the range is mapped guest memory, now host-writable.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()) };
        memory::protect(page_lo, (page_hi - page_lo) as usize, m.prot)?;
        if m.prot.contains(Prot::X) {
            self.code_gen.fetch_add(1, Ordering::Release);
        }
        Ok(())
    }

    /// Read guest memory regardless of guest protection (it must not be PROT NONE).
    pub fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), Error> {
        let (_, m) = self.covering(addr, out.len() as u64).ok_or(Error::NotMapped)?;
        if m.prot == Prot::NONE {
            return Err(Error::NotMapped);
        }
        // SAFETY: mapped and host-readable.
        unsafe { core::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len()) };
        Ok(())
    }
}

const REGION_SIZE: usize = 64 << 20;
const IBL_ENTRIES: u64 = 1 << 16;
const STUB_AREA: u64 = 64 << 10;

/// A virtual CPU. Not `Send` across a `run`: a vCPU runs on the thread that calls `run`.
pub struct Vcpu {
    engine: Arc<Engine>,
    region: LowRegion,
    ctx: *mut Context,
    stubs: Stubs,
    ibl: [u64; 2],
    cache: Bump,
    blocks: Vec<Block>,
    by_guest: HashMap<(u64, Mode), usize>,
    by_host: BTreeMap<u64, usize>,
    sites: Vec<Site>,
    mode: Mode,
    seen_gen: u64,
    pub stats: Stats,
}

#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub blocks_translated: u64,
    pub guest_insns_translated: u64,
    pub links_patched: u64,
    pub ibl_misses: u64,
    pub dispatcher_entries: u64,
    pub cache_flushes: u64,
}

impl Vcpu {
    pub fn new(engine: &Arc<Engine>) -> Result<Vcpu, Error> {
        let region = LowRegion::new(REGION_SIZE)?;
        let base = region.base;
        let ctx_size = (core::mem::size_of::<Context>() as u64 + 0xFFF) & !0xFFF;
        let ctx = base as *mut Context;
        let ibl = [base + ctx_size, base + ctx_size + IBL_ENTRIES * 16];
        let stub_lo = ibl[1] + IBL_ENTRIES * 16;
        let cache_lo = stub_lo + STUB_AREA;
        let mut stub_bump = Bump::new(stub_lo, cache_lo);
        let ctx_addr = ctx as u64;
        let stubs = stubs::build(ctx_addr, &mut |a: &mut CodeAssembler, labels: &[CodeLabel]| {
            emit_into(&mut stub_bump, a, labels).expect("stub area exhausted")
        });
        // SAFETY: freshly committed, zeroed memory owned by `region`.
        let c = unsafe { &mut *ctx };
        c.state = CpuState::default();
        c.xsave_mask = engine.caps.xcr0;
        c.xsave.0[0..2].copy_from_slice(&0x037Fu16.to_le_bytes()); // FCW
        c.xsave.0[24..28].copy_from_slice(&0x1F80u32.to_le_bytes()); // MXCSR
        c.cache_lo = stub_lo;
        c.cache_hi = base + REGION_SIZE as u64;
        c.exit_from_handler = stubs.exit_from_handler;
        Ok(Vcpu {
            engine: engine.clone(),
            region,
            ctx,
            stubs,
            ibl,
            cache: Bump::new(cache_lo, base + REGION_SIZE as u64),
            blocks: Vec::new(),
            by_guest: HashMap::new(),
            by_host: BTreeMap::new(),
            sites: Vec::new(),
            mode: Mode::X64,
            seen_gen: engine.code_gen.load(Ordering::Acquire),
            stats: Stats::default(),
        })
    }

    fn ctx(&self) -> &Context {
        unsafe { &*self.ctx }
    }

    fn ctx_mut(&mut self) -> &mut Context {
        unsafe { &mut *self.ctx }
    }

    pub fn state(&self) -> &CpuState {
        &self.ctx().state
    }

    pub fn state_mut(&mut self) -> &mut CpuState {
        &mut self.ctx_mut().state
    }

    pub fn mode(&self) -> Mode {
        self.mode
    }

    pub fn set_mode(&mut self, mode: Mode) {
        self.mode = mode;
    }

    /// The guest's XSAVE image (standard format), holding x87/SSE/AVX state between runs.
    pub fn xsave_area(&mut self) -> &mut [u8] {
        let n = self.engine.caps.xsave_size as usize;
        &mut self.ctx_mut().xsave.0[..n]
    }

    /// Read XMM register `i` (0-15) from the saved guest state.
    pub fn xmm(&self, i: usize) -> u128 {
        let o = 160 + i * 16;
        u128::from_le_bytes(self.ctx().xsave.0[o..o + 16].try_into().unwrap())
    }

    pub fn set_xmm(&mut self, i: usize, v: u128) {
        let o = 160 + i * 16;
        let x = &mut self.ctx_mut().xsave.0;
        x[o..o + 16].copy_from_slice(&v.to_le_bytes());
        x[512] |= 0b10; // XSTATE_BV.SSE: the legacy XMM image is live
    }

    /// Guest stack bounds the host TEB carries while guest code runs, so the kernel's stack growth
    /// and guard-page handling apply to the guest stack (S2c). `None` keeps the host's bounds.
    pub fn set_guest_stack(&mut self, bounds: Option<(u64, u64, u64)>) {
        self.ctx_mut().guest_stack_bounds = match bounds {
            Some((base, limit, reserve)) => [base, limit, reserve],
            None => [0; 3],
        };
    }

    /// Drop every translation.
    pub fn flush(&mut self) {
        self.blocks.clear();
        self.by_guest.clear();
        self.by_host.clear();
        self.sites.clear();
        self.cache.reset();
        for t in self.ibl {
            unsafe { core::ptr::write_bytes(t as *mut u8, 0, (IBL_ENTRIES * 16) as usize) };
        }
        self.stats.cache_flushes += 1;
    }

    fn lookup_or_translate(&mut self, pc: u64, mode: Mode) -> Result<u64, Exit> {
        if let Some(&b) = self.by_guest.get(&(pc, mode)) {
            return Ok(self.blocks[b].host);
        }
        let mut retried = false;
        loop {
            let engine = self.engine.clone();
            let exec = move |a: u64, l: u64| engine.is_executable(a, l);
            let env = Env {
                ctx: self.ctx as u64,
                exit_stub: self.stubs.exit,
                ibl_table: self.ibl[mode as usize],
                cache_lo: self.cache.lo,
                cache_hi: self.cache.hi,
                executable: &exec,
                first_site: self.sites.len(),
            };
            let host_ip = (self.cache.next + 15) & !15;
            let out = translate::translate(&env, pc, mode, host_ip)?;
            let Some(host) = self.cache.alloc(out.code.len(), 16) else {
                if retried {
                    return Err(Exit::Unsupported { pc, reason: "block larger than the code cache" });
                }
                self.flush();
                retried = true;
                continue;
            };
            debug_assert_eq!(host, host_ip);
            // SAFETY: freshly allocated cache memory.
            unsafe { core::ptr::copy_nonoverlapping(out.code.as_ptr(), host as *mut u8, out.code.len()) };
            memory::flush_icache(host, out.code.len());
            for mut s in out.sites {
                if s.patch != 0 {
                    s.patch += host;
                }
                self.sites.push(s);
            }
            let id = self.blocks.len();
            self.blocks.push(Block { guest_pc: pc, mode, host, size: out.code.len() as u32, offsets: out.offsets, metas: out.metas });
            self.by_guest.insert((pc, mode), id);
            self.by_host.insert(host, id);
            // IBL entry: (-guest_pc, host) at the low 16 bits of the guest pc.
            let e = self.ibl[mode as usize] + (pc & 0xFFFF) * 16;
            unsafe {
                *(e as *mut u64) = pc.wrapping_neg();
                *((e + 8) as *mut u64) = host;
            }
            self.stats.blocks_translated += 1;
            self.stats.guest_insns_translated += out.guest_insns as u64;
            return Ok(host);
        }
    }

    fn patch(&mut self, site: usize, target_host: u64) {
        let p = self.sites[site].patch;
        let rel = (target_host as i64 - (p as i64 + 4)) as i32;
        // SAFETY: `p` is the rel32 field of a link jump inside our cache. A 4-byte aligned store
        // isn't guaranteed here; single-vCPU M1 only patches while no guest code runs.
        unsafe { core::ptr::write_unaligned(p as *mut i32, rel) };
        memory::flush_icache(p, 4);
        self.stats.links_patched += 1;
    }

    /// Run until the guest needs the embedder.
    pub fn run(&mut self) -> Exit {
        let gen = self.engine.code_gen.load(Ordering::Acquire);
        if gen != self.seen_gen {
            self.flush();
            self.seen_gen = gen;
        }
        loop {
            let pc = self.state().rip;
            let mode = self.mode;
            let host = match self.lookup_or_translate(pc, mode) {
                Ok(h) => h,
                Err(e) => return self.deliver(e),
            };
            self.ctx_mut().host_target = host;
            self.stats.dispatcher_entries += 1;
            let reason = {
                let _cur = veh::enter(self.ctx);
                // SAFETY: the enter stub follows the Win64 ABI and returns through an exit stub.
                let f: extern "win64" fn() -> u64 = unsafe { core::mem::transmute(self.stubs.enter as usize) };
                f()
            };
            let site = (reason >> 8) as usize;
            match reason & 0xFF {
                reason::LINK => {
                    let SiteKind::Link { target } = self.sites[site].kind else { unreachable!("LINK reason on a non-link site") };
                    let site_mode = self.sites[site].mode;
                    self.state_mut().rip = target;
                    // Link only if the target can be translated; otherwise the next loop iteration
                    // reports the exit at `target`.
                    if let Ok(h) = self.lookup_or_translate(target, site_mode) {
                        self.patch(site, h);
                    }
                }
                reason::IBL_MISS => {
                    self.stats.ibl_misses += 1;
                    let t = self.ctx().ibl_target;
                    self.state_mut().rip = t;
                }
                reason::SITE => {
                    let SiteKind::Exit { exit, resume } = self.sites[site].kind else { unreachable!("SITE reason on a link site") };
                    self.state_mut().rip = resume;
                    return self.deliver(exit);
                }
                reason::FAULT => return self.recover_fault(),
                r => panic!("umi: corrupt exit reason {r:#x}"),
            }
        }
    }

    /// Apply an exit's architectural side effects before handing it to the embedder.
    fn deliver(&mut self, exit: Exit) -> Exit {
        if let Exit::Syscall { next, .. } = exit {
            if self.mode == Mode::X64 {
                let fl = self.state().rflags;
                let s = self.state_mut();
                s.gpr[reg::RCX] = next;
                s.gpr[reg::R11] = fl;
            }
        }
        if let Exit::Fault { pc, .. } = exit {
            self.state_mut().rip = pc;
        }
        exit
    }

    fn recover_fault(&mut self) -> Exit {
        let c = self.ctx();
        let host_pc = c.fault_host_pc;
        let (code, access, addr) = (c.fault_code as u32, c.fault_access, c.fault_addr);
        let meta = self.by_host.range(..=host_pc).next_back().and_then(|(_, &b)| {
            let blk = &self.blocks[b];
            (host_pc < blk.host + u64::from(blk.size)).then(|| blk.meta_at(host_pc)).flatten()
        });
        let Some(meta) = meta.filter(|m| m.guest_pc != 0) else {
            panic!("umi: host fault {code:#x} at {host_pc:#x} outside any guest instruction");
        };
        for (slot, r) in [(SPILL_RAX, reg::RAX), (SPILL_RCX, reg::RCX), (SPILL_RDX, reg::RDX)] {
            if meta.restore & (1 << slot) != 0 {
                let v = self.ctx().spill[slot];
                self.state_mut().gpr[r] = v;
            }
        }
        let fault = match code {
            // Access violation, guard page, stack overflow (a guard page inside the TEB stack bounds).
            0xC000_0005 | 0x8000_0001 | 0xC000_00FD => Fault::Access {
                addr,
                access: match access {
                    1 => Access::Write,
                    8 => Access::Execute,
                    _ => Access::Read,
                },
            },
            0xC000_0094 => Fault::DivideError,
            0xC000_0095 => Fault::Overflow,
            0xC000_001D => Fault::InvalidOpcode,
            0xC000_0096 => Fault::Privileged,
            0xC000_008D..=0xC000_0093 => Fault::X87,
            0xC000_02B4 | 0xC000_02B5 => Fault::Simd,
            0x8000_0002 => Fault::Alignment,
            c => Fault::Other(c),
        };
        self.deliver(Exit::Fault { pc: meta.guest_pc, fault })
    }
}

fn emit_into(bump: &mut Bump, a: &mut CodeAssembler, labels: &[CodeLabel]) -> Option<(u64, Vec<u64>)> {
    let ip = (bump.next + 15) & !15;
    let res = a.assemble_options(ip, BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).ok()?;
    let code = &res.inner.code_buffer;
    let at = bump.alloc(code.len(), 16)?;
    debug_assert_eq!(at, ip);
    unsafe { core::ptr::copy_nonoverlapping(code.as_ptr(), at as *mut u8, code.len()) };
    Some((at, labels.iter().map(|l| res.label_ip(l).unwrap()).collect()))
}

impl Drop for Vcpu {
    fn drop(&mut self) {
        // `region` frees the context, cache and stubs.
        let _ = &self.region;
    }
}
