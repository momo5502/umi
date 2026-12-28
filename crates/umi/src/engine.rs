//! Engine (guest memory and invalidation, shared) and Vcpu (context, code caches, dispatcher).
//!
//! Each vCPU has its own code caches (context strategy C2 embeds the vCPU's context address in its
//! translations, ARCHITECTURE §6). Code changes (guest stores into code, Engine::write/protect/
//! unmap) queue their range on every vCPU, which drops just the affected blocks (§8); running peers
//! are unlinked and waited for until they have left their caches.
//!
//! Lock order: `maps` → `space` → `invalidation`-free. Raw host accesses to guest
//! memory (read/write/guest_load/guest_store) hold `maps` across the access, so a concurrent unmap
//! or protect can't pull the memory away; protection changes happen under `space`.

use crate::context::*;
use crate::host::memory::{self, Bump, LowRegion, MemError, NearRegion};
use crate::host::space::Space;
use crate::host::veh;
use crate::state::*;
use crate::state::Seg;
use crate::stubs::{self, Stubs};
use crate::translate::{self, Block, CoverageTarget, Env, Policy, Site, SiteKind};
use iced_x86::code_asm::{CodeAssembler, CodeLabel};
use iced_x86::{BlockEncoderOptions, Code, Instruction, MemorySize, Mnemonic, OpKind, Register};

#[path = "memwatch.rs"]
mod memwatch;
use memwatch::{MemNext, MemResume, MemRetry, MemStep};
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::collections::HashSet;
use std::sync::{Arc, Mutex, RwLock};

#[derive(Debug)]
pub enum Error {
    /// The range overlaps an existing guest or host mapping.
    Occupied,
    /// No mapping covers the range.
    NotMapped,
    Host(MemError),
    /// The host lacks a feature Umi needs.
    UnsupportedHost(&'static str),
    /// The address or size is not page aligned.
    Misaligned,
}

impl From<MemError> for Error {
    fn from(e: MemError) -> Self {
        Error::Host(e)
    }
}

const PAGE: u64 = 0x1000;

const TF: u64 = 0x100;
/// RFLAGS bits a CPL3 popf/iret may change (IF and IOPL are not, at IOPL 0): CF PF AF ZF SF TF DF OF
/// NT AC ID.
const USER_FLAGS: u64 = 0x0024_4DD5;

/// Largest per-block budget chunk. The flags-free block-entry check treats a nonzero top byte of
/// the 32-bit counter as negative, so the chunk must stay below 2^24.
const CHUNK: u64 = 1 << 23;

/// The Windows x64 host's 32-bit compatibility-mode code selector, used for native execution of
/// x86 translations. Unrelated to the guest-visible selectors in `Vcpu::set_code_selectors`.
const HOST_CS32: u16 = 0x23;

#[derive(Clone, Copy)]
struct Mapping {
    size: u64,
    prot: Prot,
    /// Memory the embedder owns and mapped in as it is: never freed by the engine.
    external: bool,
}

/// Guest memory at identity addresses. Shared by all vCPUs.
pub struct Engine {
    maps: RwLock<BTreeMap<u64, Mapping>>,
    /// Host reservations backing guest mappings. Lock order: `maps`, then `space`.
    space: Mutex<Space>,
    /// Every vCPU of this engine, for cross-vCPU invalidation.
    vcpus: Mutex<Vec<std::sync::Weak<VcpuShared>>>,
    /// Serializes invalidations, so two vCPUs never suspend each other while each holds the other's
    /// locks. Held across the whole operation; a waiting vCPU holds no lock an invalidator needs.
    invalidation: Mutex<()>,
    /// Treat host-executable memory outside guest mappings as executable guest code.
    host_code: std::sync::atomic::AtomicBool,
    /// Memory-watch epoch: the thread token of a vCPU that is running a watched instruction with
    /// its peers quiesced (0: none). Readers are memory API calls and dispatcher-emulated accesses.
    epoch_holder: AtomicU64,
    epoch_readers: AtomicU64,
    caps: crate::host::HostCaps,
}

impl Engine {
    pub fn new() -> Result<Arc<Engine>, Error> {
        let caps = crate::host::detect();
        if !caps.osxsave || caps.xsave_size == 0 || caps.xsave_size as usize > XSAVE_CAPACITY {
            return Err(Error::UnsupportedHost("OS-enabled XSAVE with a <= 16 KiB area is required"));
        }
        match caps.user_shadow_stack {
            Some(false) => {}
            Some(true) => return Err(Error::UnsupportedHost("user-mode CET shadow stacks are enabled for this process")),
            None => return Err(Error::UnsupportedHost("could not determine the user-mode shadow stack policy")),
        }
        veh::install();
        Ok(Arc::new(Engine { maps: RwLock::new(BTreeMap::new()), space: Mutex::new(Space::default()), vcpus: Mutex::new(Vec::new()), invalidation: Mutex::new(()), host_code: Default::default(), epoch_holder: AtomicU64::new(0), epoch_readers: AtomicU64::new(0), caps }))
    }

    /// Hold the memory-watch epoch shared: no vCPU runs a watched instruction meanwhile.
    /// Reentrant, and free for the thread that holds it exclusively.
    pub(crate) fn epoch_read(&self) -> EpochRead<'_> {
        let me = thread_token();
        let key = self as *const Engine as usize;
        if self.epoch_holder.load(Ordering::SeqCst) == me || EPOCH_HELD.with(|h| h.borrow().contains(&key)) {
            EPOCH_HELD.with(|h| h.borrow_mut().push(key));
            return EpochRead { engine: self, counted: false };
        }
        loop {
            while self.epoch_holder.load(Ordering::SeqCst) != 0 {
                std::thread::yield_now();
            }
            self.epoch_readers.fetch_add(1, Ordering::SeqCst);
            if self.epoch_holder.load(Ordering::SeqCst) == 0 {
                break;
            }
            self.epoch_readers.fetch_sub(1, Ordering::SeqCst);
        }
        EPOCH_HELD.with(|h| h.borrow_mut().push(key));
        EpochRead { engine: self, counted: true }
    }

    /// Take the memory-watch epoch exclusively for this thread until the guard drops. The caller
    /// then quiesces its peers.
    pub(crate) fn epoch_acquire(self: &Arc<Self>) -> EpochGuard {
        let me = thread_token();
        while self.epoch_holder.compare_exchange(0, me, Ordering::SeqCst, Ordering::SeqCst).is_err() {
            std::thread::yield_now();
        }
        let guard = EpochGuard { engine: self.clone() };
        while self.epoch_readers.load(Ordering::SeqCst) != 0 {
            std::thread::yield_now();
        }
        guard
    }

    /// Whether any page of `[addr, addr+len)` outside guest mappings is host memory.
    pub(crate) fn host_only(&self, addr: u64, len: u64) -> bool {
        let maps = self.maps.read().unwrap();
        let end = addr.saturating_add(len.max(1));
        let mut cur = addr & !(PAGE - 1);
        // Walk the gaps between guest mappings (the host query steps by host regions).
        while cur < end {
            if let Some((&base, m)) = maps.range(..=cur).next_back() {
                if cur < base + m.size {
                    cur = base + m.size;
                    continue;
                }
            }
            let gap_end = maps.range(cur..).next().map_or(end, |(&b, _)| b.min(end));
            if memory::host_mapped(cur, gap_end - cur) {
                return true;
            }
            cur = gap_end;
        }
        false
    }

    /// Another thread holds the epoch: a vCPU must not enter its cache.
    pub(crate) fn epoch_blocks(&self, me: u64) -> bool {
        let h = self.epoch_holder.load(Ordering::SeqCst);
        h != 0 && h != me
    }

    /// Make every other vCPU leave its cache (it can't enter again while the caller holds the
    /// epoch). Like `invalidate`'s quiescence, under the invalidation lock.
    pub(crate) fn quiesce_peers(&self, me: *const VcpuShared) {
        let _serial = self.invalidation.lock().unwrap();
        // Allocate before suspending anyone: a suspended thread may hold the heap lock.
        let list: Vec<_> = {
            let mut vcpus = self.vcpus.lock().unwrap();
            vcpus.retain(|w| w.strong_count() > 0);
            vcpus.iter().filter_map(|w| w.upgrade()).filter(|v| Arc::as_ptr(v) != me).collect()
        };
        for v in list {
            let exits = v.exits.load(Ordering::SeqCst);
            if !v.in_cache.load(Ordering::SeqCst) {
                continue;
            }
            v.unlinked.fetch_add(1, Ordering::Relaxed);
            v.unlink_all();
            while v.in_cache.load(Ordering::SeqCst) && v.exits.load(Ordering::SeqCst) == exits {
                std::thread::yield_now();
            }
        }
    }

    pub fn host_caps(&self) -> &crate::host::HostCaps {
        &self.caps
    }

    /// Map zeroed guest memory at exactly `[addr, addr+size)` (page aligned). Never clobbers: fails
    /// with `Occupied` if the range overlaps a guest mapping, or if host memory lives in any 64 KiB
    /// granule the range touches (Windows' reservation granularity; guest mappings can share
    /// granules with each other, not with the host).
    pub fn map(&self, addr: u64, size: u64, prot: Prot) -> Result<(), Error> {
        let _epoch = self.epoch_read();
        if !addr.is_multiple_of(PAGE) || !size.is_multiple_of(PAGE) || size == 0 {
            return Err(Error::Misaligned);
        }
        let end = addr.checked_add(size).ok_or(Error::Misaligned)?;
        let mut maps = self.maps.write().unwrap();
        if let Some((&s, m)) = maps.range(..end).next_back() {
            if s + m.size > addr {
                return Err(Error::Occupied);
            }
        }
        self.space.lock().unwrap().map(addr, size, prot).map_err(|_| Error::Occupied)?;
        maps.insert(addr, Mapping { size, prot, external: false });
        Ok(())
    }

    /// Make memory the embedder already owns at `[addr, addr+size)` (page aligned) guest memory at
    /// its own address, with `prot`. The engine never frees it: unmapping only forgets it. Address
    /// space reserved with `reserve` and still without guest pages is handed over to the embedder,
    /// who gives back what is left of it with `reclaim` once its mapping there is gone.
    /// Fails with `Occupied` if it overlaps a guest mapping or other engine address space.
    pub fn map_external(&self, addr: u64, size: u64, prot: Prot) -> Result<(), Error> {
        let _epoch = self.epoch_read();
        if !addr.is_multiple_of(PAGE) || !size.is_multiple_of(PAGE) || size == 0 {
            return Err(Error::Misaligned);
        }
        let end = addr.checked_add(size).ok_or(Error::Misaligned)?;
        let mut maps = self.maps.write().unwrap();
        if let Some((&s, m)) = maps.range(..end).next_back() {
            if s + m.size > addr {
                return Err(Error::Occupied);
            }
        }
        let mut space = self.space.lock().unwrap();
        let mut owned = false;
        space.owned_in(addr, end, |_, _| owned = true);
        #[cfg(not(target_os = "linux"))]
        if owned && !space.can_disown(addr, size) {
            return Err(Error::Occupied);
        }
        // Protect first: a failure leaves the reservations the engine's.
        space.protect(addr, size, prot, None)?;
        if owned {
            #[cfg(target_os = "linux")]
            space.disown_split(addr, size, |lo, hi| {
                let mut total = 0u64;
                let first = maps.range(..=lo).next_back().map_or(lo, |(&s, _)| s);
                for (&s, m) in maps.range(first..hi) {
                    if m.external {
                        continue;
                    }
                    let a = s.max(lo);
                    let b = (s + m.size).min(hi);
                    if b > a {
                        total += (b - a) / PAGE;
                    }
                }
                total
            });
            #[cfg(not(target_os = "linux"))]
            space.disown(addr, size);
        }
        maps.insert(addr, Mapping { size, prot, external: true });
        Ok(())
    }

    /// The embedder's mapping over address space `map_external` took over in `[addr, addr+size)`
    /// is gone (e.g. a driver unmapped a placed mapping, keeping the range reserved): release what
    /// is left there. Fails with `Occupied` while a guest mapping is still in the range.
    pub fn reclaim(&self, addr: u64, size: u64) -> Result<(), Error> {
        let _epoch = self.epoch_read();
        let end = addr.checked_add(size).ok_or(Error::Misaligned)?;
        let maps = self.maps.read().unwrap();
        if maps.range(..end).next_back().is_some_and(|(&s, m)| s + m.size > addr) {
            return Err(Error::Occupied);
        }
        Ok(self.space.lock().unwrap().reclaim(addr, size)?)
    }

    #[doc(hidden)]
    #[cfg(target_os = "linux")]
    pub fn fail_next_host_query(&self) {
        self.space.lock().unwrap().fail_next_host_query();
    }

    /// Change the protection of an entire existing mapping.
    pub fn protect(&self, addr: u64, prot: Prot) -> Result<(), Error> {
        let _epoch = self.epoch_read();
        let mut maps = self.maps.write().unwrap();
        let m = maps.get_mut(&addr).ok_or(Error::NotMapped)?;
        self.space.lock().unwrap().protect(addr, m.size, prot, Some(&[(addr, m.size, m.prot)]))?;
        m.prot = prot;
        let size = m.size;
        drop(maps);
        self.invalidate(Some((addr, addr + size)), None);
        Ok(())
    }

    /// Split the mapping straddling `at` (if any) into two with the same protection.
    fn split_at(maps: &mut BTreeMap<u64, Mapping>, at: u64) {
        if let Some((&s, &m)) = maps.range(..at).next_back() {
            if s + m.size > at {
                maps.insert(s, Mapping { size: at - s, prot: m.prot, external: m.external });
                maps.insert(at, Mapping { size: s + m.size - at, prot: m.prot, external: m.external });
            }
        }
    }

    /// Change the protection of `[addr, addr+size)` (page aligned), which must be fully mapped
    /// (possibly by several mappings); mappings are split at the range's ends.
    pub fn protect_range(&self, addr: u64, size: u64, prot: Prot) -> Result<(), Error> {
        let _epoch = self.epoch_read();
        if !addr.is_multiple_of(PAGE) || !size.is_multiple_of(PAGE) || size == 0 {
            return Err(Error::Misaligned);
        }
        let end = addr.checked_add(size).ok_or(Error::Misaligned)?;
        let mut maps = self.maps.write().unwrap();
        if !Self::covered(&maps, addr, end) {
            return Err(Error::NotMapped);
        }
        Self::split_at(&mut maps, addr);
        Self::split_at(&mut maps, end);
        let before: Vec<_> = maps.range(addr..end).map(|(&a, m)| (a, m.size, m.prot)).collect();
        self.space.lock().unwrap().protect(addr, size, prot, Some(&before))?;
        for (_, m) in maps.range_mut(addr..end) {
            m.prot = prot;
        }
        drop(maps);
        self.invalidate(Some((addr, end)), None);
        Ok(())
    }

    /// Unmap whatever is mapped in `[addr, addr+size)` (page aligned); mappings straddling the
    /// range's ends are split and keep their outside parts.
    pub fn unmap_range(&self, addr: u64, size: u64) -> Result<(), Error> {
        let _epoch = self.epoch_read();
        if !addr.is_multiple_of(PAGE) || !size.is_multiple_of(PAGE) || size == 0 {
            return Err(Error::Misaligned);
        }
        let end = addr.checked_add(size).ok_or(Error::Misaligned)?;
        let mut maps = self.maps.write().unwrap();
        Self::split_at(&mut maps, addr);
        Self::split_at(&mut maps, end);
        let inside: Vec<(u64, u64, bool)> = maps.range(addr..end).map(|(&s, m)| (s, m.size, m.external)).collect();
        if inside.is_empty() {
            return Ok(());
        }
        {
            let mut space = self.space.lock().unwrap();
            for (s, n, external) in inside {
                maps.remove(&s);
                if !external {
                    space.unmap(s, n);
                }
            }
        }
        drop(maps);
        self.invalidate(Some((addr, end)), None);
        Ok(())
    }

    /// Whether `[lo, hi)` is mapped without holes.
    fn covered(maps: &BTreeMap<u64, Mapping>, lo: u64, hi: u64) -> bool {
        let mut a = lo;
        while a < hi {
            match maps.range(..=a).next_back() {
                Some((&s, m)) if s + m.size > a => a = s + m.size,
                _ => return false,
            }
        }
        true
    }

    /// Reserve guest address space `[addr, addr+size)` (rounded out to 64 KiB) without mapping it,
    /// so the host can't allocate there; later `map`s inside it succeed. Fails with `Occupied` if
    /// the host owns any of it.
    pub fn reserve(&self, addr: u64, size: u64) -> Result<(), Error> {
        let _epoch = self.epoch_read();
        addr.checked_add(size).ok_or(Error::Misaligned)?;
        let _maps = self.maps.write().unwrap();
        self.space.lock().unwrap().reserve_range(addr, size).map_err(|_| Error::Occupied)
    }

    /// Drop the guest reservations inside `[addr, addr+size)`; host address space without guest
    /// pages is given back.
    pub fn release(&self, addr: u64, size: u64) {
        let _epoch = self.epoch_read();
        let _maps = self.maps.write().unwrap();
        self.space.lock().unwrap().release_range(addr, size.min(u64::MAX - addr));
    }

    /// Whether `addr` lies in host address space the engine holds for guest memory (mapped or
    /// reserved). Anything else not free in the host belongs to the host.
    pub fn owns(&self, addr: u64) -> bool {
        self.space.lock().unwrap().owns(addr)
    }

    /// The host address ranges the engine holds for guest memory (mapped or reserved) that overlap
    /// `[lo, hi)`, merged and in address order.
    pub fn owned_ranges(&self, lo: u64, hi: u64) -> Vec<(u64, u64)> {
        let mut out: Vec<(u64, u64)> = Vec::new();
        if hi <= lo {
            return out;
        }
        self.space.lock().unwrap().owned_in(lo, hi, |b, e| match out.last_mut() {
            Some(last) if last.1 == b => last.1 = e,
            _ => out.push((b, e)),
        });
        out
    }

    pub fn unmap(&self, addr: u64) -> Result<(), Error> {
        let _epoch = self.epoch_read();
        let mut maps = self.maps.write().unwrap();
        let m = maps.remove(&addr).ok_or(Error::NotMapped)?;
        if !m.external {
            self.space.lock().unwrap().unmap(addr, m.size);
        }
        drop(maps);
        self.invalidate(Some((addr, addr + m.size)), None);
        Ok(())
    }

    /// The mapping containing all of `[addr, addr+len)`, looked up in a held `maps` guard.
    fn find(maps: &BTreeMap<u64, Mapping>, addr: u64, len: u64) -> Option<(u64, Mapping)> {
        let end = addr.checked_add(len)?;
        let (&s, &m) = maps.range(..=addr).next_back()?;
        (end <= s + m.size).then_some((s, m))
    }

    fn covering(&self, addr: u64, len: u64) -> Option<(u64, Mapping)> {
        Self::find(&self.maps.read().unwrap(), addr, len)
    }

    /// Whether guest memory at `addr` still holds `snapshot` (false if any byte is unmapped or
    /// unreadable). Compares in place under the mapping lock, no copy.
    pub(crate) fn source_matches(&self, addr: u64, snapshot: &[u8]) -> bool {
        let maps = self.maps.read().unwrap();
        let Some(pieces) = Self::pieces(&maps, addr, snapshot.len() as u64) else { return false };
        if pieces.as_slice().any(|(_, _, m)| m.prot == Prot::NONE) {
            return false;
        }
        // SAFETY: mapped (held `maps`), host-readable memory.
        unsafe { core::slice::from_raw_parts(addr as *const u8, snapshot.len()) == snapshot }
    }

    /// The mappings covering `[addr, addr+len)` as contiguous pieces (`addr`, `len`, mapping), or
    /// None if any byte is unmapped. Accesses may straddle adjacent mappings, like on hardware.
    /// Emulated accesses are at most 8 bytes, so at most two pieces: fixed storage, no allocation.
    fn pieces(maps: &BTreeMap<u64, Mapping>, addr: u64, len: u64) -> Option<Pieces> {
        let end = addr.checked_add(len)?;
        let mut out = Pieces::default();
        let mut a = addr;
        while a < end {
            let (&s, &m) = maps.range(..=a).next_back()?;
            let m_end = s + m.size;
            if a >= m_end {
                return None;
            }
            let e = end.min(m_end);
            out.push((a, e - a, m))?;
            a = e;
        }
        Some(out)
    }

    /// Whether code on `page` is translated with source checks: the guest may write it, so its
    /// blocks compare their own bytes at entry and after every store they make (ARCHITECTURE §8).
    /// Such pages are never write-protected: a host fault there would make the host's exception
    /// dispatch write its frame below the guest's stack pointer, over data the guest keeps there.
    pub(crate) fn is_unprotected_code(&self, page: u64) -> bool {
        let page = page & !(PAGE - 1);
        let maps = self.maps.read().unwrap();
        maps.range(..=page).next_back().is_some_and(|(&s, m)| page < s + m.size && m.prot.contains(Prot::W) && m.prot.contains(Prot::X))
    }

    /// Whether `[addr, addr+len)` lies in one executable guest mapping.
    pub fn is_executable(&self, addr: u64, len: u64) -> bool {
        match self.covering(addr, len) {
            Some((_, m)) => m.prot.contains(Prot::X),
            None => self.host_code.load(Ordering::Relaxed) && memory::host_executable(addr, len),
        }
    }

    /// Instrumentation mode: let guests execute the host process's own code (any host-executable
    /// memory outside guest mappings counts as executable guest code). Data accesses always were
    /// identity-mapped host accesses; this extends that to instruction fetches.
    pub fn set_host_code(&self, on: bool) {
        self.host_code.store(on, Ordering::Relaxed);
        self.invalidate(None, None);
    }

    /// Write guest memory regardless of guest protection, and invalidate translations.
    pub fn write(&self, addr: u64, data: &[u8]) -> Result<(), Error> {
        let _epoch = self.epoch_read();
        if data.is_empty() {
            return Ok(());
        }
        let maps = self.maps.read().unwrap();
        if let Some(prot) = Self::single_mapping_protection(&maps, addr, data.len() as u64).filter(|p| p.contains(Prot::W)) {
            // SAFETY: the maps read lock keeps the writable mapping alive throughout the copy.
            unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()) };
            drop(maps);
            if prot.contains(Prot::X) {
                self.invalidate(Some((addr, addr + data.len() as u64)), None);
            }
            return Ok(());
        }
        let pieces = Self::walk(&maps, addr, data.len() as u64).ok_or(Error::NotMapped)?;
        // SAFETY: mapped guest memory (held `maps`); every piece is already or temporarily
        // host-writable.
        self.with_host_access(pieces.iter().copied().filter(|&(_, _, p)| !p.contains(Prot::W)), |_| Prot::RW, || unsafe {
            core::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len())
        })?;
        drop(maps);
        if pieces.iter().any(|&(_, _, prot)| prot.contains(Prot::X)) {
            self.invalidate(Some((addr, addr + data.len() as u64)), None);
        }
        Ok(())
    }

    fn with_host_access(
        &self,
        pieces: impl Iterator<Item = (u64, u64, Prot)> + Clone,
        opened: impl Fn(Prot) -> Prot,
        access: impl FnOnce(),
    ) -> Result<(), Error> {
        let space = self.space.lock().unwrap();
        let span = |a: u64, n: u64| (a & !(PAGE - 1), ((a + n + PAGE - 1) & !(PAGE - 1)) - (a & !(PAGE - 1)));
        let mut changed = 0;
        let mut result = Ok(());
        for (a, n, p) in pieces.clone() {
            let (lo, size) = span(a, n);
            if let Err(e) = space.protect(lo, size, opened(p), Some(&[(lo, size, p)])) {
                result = Err(e);
                break;
            }
            changed += 1;
        }
        if result.is_ok() {
            access();
        }
        for (a, n, p) in pieces.take(changed) {
            let (lo, size) = span(a, n);
            let restored = space.protect(lo, size, p, Some(&[(lo, size, opened(p))]));
            result = result.and(restored);
        }
        result.map_err(Error::from)
    }

    fn single_mapping_protection(maps: &BTreeMap<u64, Mapping>, addr: u64, len: u64) -> Option<Prot> {
        let end = addr.checked_add(len)?;
        let (&start, mapping) = maps.range(..=addr).next_back()?;
        (end <= start.checked_add(mapping.size)?).then_some(mapping.prot)
    }

    /// The mappings covering `[addr, addr+len)` as (start, length, protection) pieces, or None if
    /// any byte is unmapped. Unlike `pieces`, any number of them.
    fn walk(maps: &BTreeMap<u64, Mapping>, addr: u64, len: u64) -> Option<Vec<(u64, u64, Prot)>> {
        let end = addr.checked_add(len)?;
        let mut out = Vec::new();
        let mut a = addr;
        while a < end {
            let (&s, m) = maps.range(..=a).next_back()?;
            let m_end = s + m.size;
            if a >= m_end {
                return None;
            }
            let e = end.min(m_end);
            out.push((a, e - a, m.prot));
            a = e;
        }
        Some(out)
    }

    /// Guest code in `range` (`None`: everything) changed. Every vCPU queues the range and drops
    /// the affected translations at its next dispatcher entry (only those blocks, not its whole
    /// cache). Running vCPUs other than `except` (the caller's own) are made to reach their
    /// dispatcher: each is suspended while its direct links are restored to their dispatcher stubs
    /// and its IBL tables reset; the suspension orders the patch against its instruction fetches.
    /// A vCPU's own cache memory is only ever freed by itself, so code it is still running stays
    /// valid.
    pub(crate) fn invalidate(&self, range: Option<(u64, u64)>, except: Option<*const VcpuShared>) {
        let _serial = self.invalidation.lock().unwrap();
        // Allocate before suspending anyone: a suspended thread may hold the heap lock.
        let list: Vec<_> = {
            let mut vcpus = self.vcpus.lock().unwrap();
            vcpus.retain(|w| w.strong_count() > 0);
            vcpus.iter().filter_map(|w| w.upgrade()).collect()
        };
        // Only vCPUs with code translated from the range are affected. A translation records its
        // pages before decoding, so one that starts after this check reads the changed bytes.
        let list: Vec<_> = list
            .into_iter()
            .filter(|v| match range {
                None => true,
                Some((lo, hi)) => v.code_pages.lock().unwrap().range(lo & !(PAGE - 1)..hi).next().is_some(),
            })
            .collect();
        for v in &list {
            let mut q = v.pending.lock().unwrap();
            // Bounded while the vCPU is idle: a full flush subsumes everything, and a range already
            // covered by a queued one adds nothing.
            match range {
                None => {
                    q.clear();
                    q.push(None);
                }
                Some((lo, hi)) => {
                    let covered = q.iter().any(|e| match *e {
                        None => true,
                        Some((l, h)) => l <= lo && hi <= h,
                    });
                    if !covered {
                        q.push(range);
                    }
                }
            }
            drop(q);
            v.pending_flag.store(true, Ordering::SeqCst);
        }
        for v in list {
            if Some(Arc::as_ptr(&v)) == except {
                continue;
            }
            // Quiescence: a peer inside translated code may still be running a stale block. Unlink
            // it, then wait until it has left the cache; it can't enter again without seeing
            // `pending_flag` (it sets `in_cache` and then rechecks the flag, both SeqCst). So once
            // this returns, no peer runs code translated before the change. Leaving the cache takes
            // no lock, so waiting under the invalidation lock can't deadlock; a vCPU in its
            // dispatcher (e.g. another writer) is never waited for.
            let exits = v.exits.load(Ordering::SeqCst);
            v.unlinked.fetch_add(1, Ordering::Relaxed);
            v.unlink_all();
            while v.in_cache.load(Ordering::SeqCst) && v.exits.load(Ordering::SeqCst) == exits {
                std::thread::yield_now();
            }
        }
    }

    /// Store to guest memory as the guest would: requires write permission. Invalidates
    /// translations if the target is also executable.
    /// `vcpu`: the storing vCPU (it isn't unlinked: it is in its dispatcher).
    pub(crate) fn guest_store(&self, addr: u64, data: &[u8], vcpu: Option<*const VcpuShared>) -> Result<(), Fault> {
        let _epoch = self.epoch_read();
        let maps = self.maps.read().unwrap();
        let len = data.len() as u64;
        let pieces = Self::pieces(&maps, addr, len).ok_or(Fault::Access { addr, access: Access::Write })?;
        // All-or-nothing: every piece must be writable before any byte is stored.
        if let Some((a, _, _)) = pieces.as_slice().find(|(_, _, m)| !m.prot.contains(Prot::W)) {
            return Err(Fault::Access { addr: a, access: Access::Write });
        }
        let code = pieces.as_slice().any(|(_, _, m)| m.prot.contains(Prot::X));
        // SAFETY: mapped (held `maps`), guest-writable, host-writable memory.
        unsafe { core::ptr::copy_nonoverlapping(data.as_ptr(), addr as *mut u8, data.len()) };
        drop(maps);
        if code {
            self.invalidate(Some((addr, addr + len)), vcpu);
        }
        Ok(())
    }

    /// Load from guest memory as the guest would: requires read permission.
    pub(crate) fn guest_load(&self, addr: u64, out: &mut [u8]) -> Result<(), Fault> {
        let _epoch = self.epoch_read();
        let maps = self.maps.read().unwrap();
        let pieces = Self::pieces(&maps, addr, out.len() as u64).ok_or(Fault::Access { addr, access: Access::Read })?;
        if let Some((a, _, _)) = pieces.as_slice().find(|(_, _, m)| !m.prot.contains(Prot::R)) {
            return Err(Fault::Access { addr: a, access: Access::Read });
        }
        // SAFETY: mapped (held `maps`), host-readable memory.
        unsafe { core::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    /// Read guest memory regardless of guest protection (it must not be PROT NONE).
    pub fn read(&self, addr: u64, out: &mut [u8]) -> Result<(), Error> {
        let _epoch = self.epoch_read();
        self.read_inner(addr, out)
    }

    /// `read` without the epoch (its caller holds it).
    pub(crate) fn read_inner(&self, addr: u64, out: &mut [u8]) -> Result<(), Error> {
        if out.is_empty() {
            return Ok(());
        }
        let maps = self.maps.read().unwrap();
        if Self::single_mapping_protection(&maps, addr, out.len() as u64).is_some_and(|p| p.contains(Prot::R)) {
            // SAFETY: the maps read lock keeps the readable mapping alive throughout the copy.
            unsafe { core::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len()) };
            return Ok(());
        }
        let pieces = Self::walk(&maps, addr, out.len() as u64).ok_or(Error::NotMapped)?;
        let hidden = |p: Prot| !p.contains(Prot::R);
        if !pieces.iter().any(|&(_, _, p)| hidden(p)) {
            // SAFETY: mapped (held `maps`) and host-readable.
            unsafe { core::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len()) };
            return Ok(());
        }
        // Guest-unreadable pieces (no-access, execute-only) are made host-readable for the copy.
        // SAFETY: mapped (held `maps`) and host-readable while the copy runs.
        self.with_host_access(pieces.iter().copied().filter(|&(_, _, p)| hidden(p)), |p| p | Prot::R, || unsafe {
            core::ptr::copy_nonoverlapping(addr as *const u8, out.as_mut_ptr(), out.len())
        })
    }
}

thread_local! {
    /// Engines whose memory-watch epoch this thread holds shared (once per nested hold).
    static EPOCH_HELD: core::cell::RefCell<Vec<usize>> = const { core::cell::RefCell::new(Vec::new()) };
    static TOKEN: u8 = const { 0 };
}

/// A nonzero token unique to the calling thread.
pub(crate) fn thread_token() -> u64 {
    TOKEN.with(|t| t as *const u8 as u64)
}

pub(crate) struct EpochRead<'a> {
    engine: &'a Engine,
    counted: bool,
}

impl Drop for EpochRead<'_> {
    fn drop(&mut self) {
        let key = self.engine as *const Engine as usize;
        EPOCH_HELD.with(|h| {
            let mut h = h.borrow_mut();
            if let Some(i) = h.iter().rposition(|&k| k == key) {
                h.remove(i);
            }
        });
        if self.counted {
            self.engine.epoch_readers.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// The memory-watch epoch, held exclusively.
pub(crate) struct EpochGuard {
    engine: Arc<Engine>,
}

impl Drop for EpochGuard {
    fn drop(&mut self) {
        self.engine.epoch_holder.store(0, Ordering::SeqCst);
    }
}

const REGION_SIZE: usize = 64 << 20;
const IBL_ENTRIES: u64 = 1 << 16;
const STUB_AREA: u64 = 64 << 10;
const NEAR_REGION_SIZE: usize = 64 << 20;

/// A virtual CPU. Not `Send` across a `run`: a vCPU runs on the thread that calls `run`.
pub struct Vcpu {
    engine: Arc<Engine>,
    shared: Arc<VcpuShared>,
    region: Arc<LowRegion>,
    ctx: *mut Context,
    stubs: Stubs,
    ibl: [u64; 2],
    /// Code caches: [0] is in the low region (all x86 code, and x64 code within reach), the rest
    /// are near-guest regions for far x64 code.
    caches: Vec<Bump>,
    /// Backing memory of `caches[1..]`.
    near: Vec<Arc<NearRegion>>,
    blocks: Vec<Block>,
    by_guest: HashMap<(u64, Mode), usize>,
    /// Blocks containing instructions a trap can select (see `set_trap`).
    trap_blocks: Vec<usize>,
    by_host: BTreeMap<u64, usize>,
    sites: Vec<Site>,
    mode: Mode,
    /// Code selectors that mean x86 and x64 for far transfers (Windows: 0x23 / 0x33).
    code_selectors: (u16, u16),
    /// Guest page -> blocks with code on it (for per-page invalidation).
    page_blocks: HashMap<u64, Vec<usize>>,
    /// Block -> link sites patched to jump into it.
    incoming: HashMap<usize, HashSet<usize>>,
    policy: Policy,
    edge_map: u64,
    coverage_mode: CoverageMode,
    coverage_slots: HashMap<u64, u64>,
    coverage_pcs: Vec<u64>,
    coverage_ranges: Vec<(u64, u64)>,
    coverage_slabs: Vec<LowRegion>,
    coverage_slab_size: usize,
    /// Total instruction budget beyond the current chunk (`None` = unlimited).
    budget: Option<u64>,
    /// After an `Exit::Hook`, the next run starts with this instruction without its hook (and
    /// without its block hook, if that block was already reported).
    hook_skip: Option<(u64, Mode, bool)>,
    /// After an `Exit::Block`, the next run continues into that block's body.
    block_resume: Option<BlockResume>,
    /// Watched ranges by kind (`MemAccess::Read`, `MemAccess::Write`).
    watch: [Vec<(u64, u64)>; 2],
    /// Events of the last `Exit::Memory`: (kind, addr, size, offset into `mem_data`).
    mem_events: Vec<(MemAccess, u64, usize, usize)>,
    mem_data: Vec<u8>,
    /// A watched instruction running under the memory-watch epoch.
    mem_step: Option<MemStep>,
    /// After an `Exit::Memory`: where the next run continues.
    mem_resume: Option<MemResume>,
    /// Run the instruction at this PC (and the rest of its block) again: `skip_mem` without its
    /// watch check (it was checked and touches nothing watched).
    mem_retry: Option<MemRetry>,
    /// The translations that continue a logical block at an instruction the dispatcher found
    /// touching nothing watched (its watch check skipped), by (pc, mode, block reported, instructions
    /// left): later executions that find the same reuse them. Until a flush.
    unwatched: HashMap<(u64, Mode, bool, usize), usize>,
    /// An exit owed after an `Exit::Memory` (the single-step trap of the same instruction).
    pending_exits: std::collections::VecDeque<Exit>,
    hooks: BTreeMap<u64, (u64, u64)>,
    next_hook: u64,
    stoppable: bool,
    /// Selector values the current translations were made with, but for CS (index 1), which
    /// follows from each block's mode (`code_selectors`).
    translated_selectors: [u16; 6],
    pub stats: Stats,
}

#[derive(Clone, Copy)]
struct Temp {
    skip_hook: bool,
    skip_block_hook: bool,
    skip_mem: bool,
    step: bool,
    max_insns: usize,
}

impl Temp {
    fn new(max_insns: usize) -> Self {
        Temp { skip_hook: false, skip_block_hook: false, skip_mem: false, step: false, max_insns }
    }
}

/// A block whose basic-block hook fired: it already passed its entry checks and was charged.
#[derive(Clone, Copy)]
struct BlockResume {
    pc: u64,
    mode: Mode,
    /// Host address of the block's code after the hook exit.
    body: u64,
    block: usize,
    /// Budget charged for the block (0 for an uncounted block).
    charged: usize,
    /// The budget was replaced while the hook ran: the block must pass its budget check again.
    rebudget: bool,
    /// The block came after an execution hook exit at its first instruction (which must not fire
    /// again if the block is translated anew).
    after_hook: bool,
    /// `Stats::cache_flushes` when the hook fired: `block` is only valid while it is unchanged.
    flushes: u64,
    /// The instruction limit the block was translated with.
    max_insns: usize,
}

/// Identifies an execution hook (see `Vcpu::add_exec_hook`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HookId(pub u64);

/// Requests a stop of a vCPU from any thread. A running vCPU notices it at its next block entry
/// when it is in controlled mode (`Vcpu::set_stoppable(true)`, or a budget is set); otherwise at its
/// next return to the dispatcher.
#[derive(Clone)]
pub struct StopHandle {
    region: Arc<LowRegion>,
    flag: u64,
}

// SAFETY: the flag is an aligned u64 in memory kept alive by `region`, only accessed atomically.
unsafe impl Send for StopHandle {}
unsafe impl Sync for StopHandle {}

/// The part of a vCPU other threads may touch (for invalidation).
pub(crate) struct VcpuShared {
    /// Changed guest code ranges this vCPU must drop translations for (`None` = everything).
    pending: Mutex<Vec<Option<(u64, u64)>>>,
    /// Set (SeqCst) whenever `pending` gets work.
    pending_flag: std::sync::atomic::AtomicBool,
    /// The vCPU is executing translated code (between entering and leaving the cache).
    in_cache: std::sync::atomic::AtomicBool,
    /// Incremented every time the vCPU leaves the cache.
    exits: AtomicU64,
    /// Patched link jumps: rel32 address -> original rel32 (pointing at the dispatcher stub).
    links: Mutex<HashMap<u64, i32>>,
    /// Guest pages this vCPU has translated code from (a superset: cleared only by a full flush).
    /// An invalidation leaves a vCPU without code in its range alone.
    code_pages: Mutex<std::collections::BTreeSet<u64>>,
    unlinked: AtomicU64,
    /// The host thread inside `run`, if any (a real handle, owned).
    thread: Mutex<Option<crate::host::thread::Thread>>,
    ibl: [u64; 2],
    ibl_miss: [u64; 2],
    /// Keep the memory the addresses above point into alive as long as anyone can reach this
    /// (an invalidating thread may hold it while the vCPU itself is dropped).
    _low: Arc<LowRegion>,
    near: Mutex<Vec<Arc<NearRegion>>>,
}


impl VcpuShared {
    fn reset_ibl(&self) {
        for m in 0..2 {
            let t = self.ibl[m] as *mut u64;
            for i in 0..IBL_ENTRIES as usize {
                // SAFETY: the table lies in the vCPU's low region.
                unsafe { core::ptr::write_volatile(t.add(i), self.ibl_miss[m]) };
            }
        }
    }

    /// Undo all direct links and reset the IBL tables; suspends the vCPU's thread meanwhile.
    fn unlink_all(&self) {
        // Holding `links` keeps the vCPU from patching concurrently; holding `thread` keeps it
        // from leaving/entering `run` (it takes this lock around run).
        let mut links = self.links.lock().unwrap();
        let thread = self.thread.lock().unwrap();
        // An idle vCPU needs nothing here: it drains its queue when `run` starts.
        let Some(t) = thread.as_ref() else { return };
        // If the thread can't be stopped, don't touch code it may be executing; it still drops the
        // affected translations at its next dispatcher entry (via `pending`).
        let Some(_suspended) = t.suspend() else { return };
        for (&p, &rel) in links.iter() {
            // SAFETY: a link rel32 inside the vCPU's cache; its thread is suspended or not in run.
            unsafe { core::ptr::write_unaligned(p as *mut i32, rel) };
            memory::flush_icache(p, 4); // before the thread resumes
        }
        links.clear();
        self.reset_ibl();
    }
}

impl StopHandle {
    pub fn stop(&self) {
        let _ = &self.region;
        // SAFETY: see above.
        unsafe { (*(self.flag as *const AtomicU64)).store(1, Ordering::Release) };
    }

    /// Withdraw a stop request that no run has consumed yet (e.g. one made while the vCPU was idle).
    pub fn clear(&self) {
        // SAFETY: see above.
        unsafe { (*(self.flag as *const AtomicU64)).store(0, Ordering::Release) };
    }
}


#[derive(Default, Debug, Clone, Copy)]
pub struct Stats {
    pub blocks_translated: u64,
    pub guest_insns_translated: u64,
    pub links_patched: u64,
    pub ibl_misses: u64,
    /// Exits to resolve a not-yet-linked direct branch.
    pub link_exits: u64,
    /// Exits at a site (syscalls, traps, hooks, emulated instructions, check failures, ...).
    pub site_exits: u64,
    /// Basic-block hook exits (also counted in `site_exits`).
    pub block_hook_exits: u64,
    /// Memory-watch checks that left translated code, watched instructions run alone, and the
    /// events they reported.
    pub mem_watch_exits: u64,
    pub mem_steps: u64,
    pub mem_events: u64,
    /// Unwatched continuations translated (see `Vcpu::unwatched`), and reused.
    pub unwatched_translated: u64,
    pub unwatched_reused: u64,
    /// Exits for a host fault in translated code.
    pub fault_exits: u64,
    /// Times another vCPU's invalidation selected this one for unlinking (all links restored, IBL
    /// reset). Counted even when this vCPU was idle, which leaves nothing to undo.
    pub unlinked_by_peers: u64,
    pub dispatcher_entries: u64,
    pub cache_flushes: u64,
    /// Flushes because a code cache was full, by cache index (0: the low region).
    pub full_cache_flushes: [u64; MAX_CACHE_REGIONS],
    /// Flushes for a policy change (hooks, budget, stoppability).
    pub policy_flushes: u64,
    /// Flushes because a segment selector changed from the one code was translated with.
    pub selector_flushes: u64,
    /// Flushes for an invalidation of all code.
    pub invalidate_all_flushes: u64,
    /// Bytes each code cache held when it was last flushed.
    pub flushed_cache_bytes: [u64; MAX_CACHE_REGIONS],
    pub far_transfers: u64,
    /// Blocks dropped because their guest code changed (per-page invalidation).
    pub blocks_invalidated: u64,
    pub checked_blocks_translated: u64,
    /// Checked code: block-entry checks that found changed source (retranslated before running).
    pub entry_check_mismatches: u64,
    /// Checked code: post-store checks that found the block's remaining source changed.
    pub post_store_check_exits: u64,
    /// Checked code: fault exits from checked blocks whose source had changed (e.g. a partial REP).
    pub fault_recheck_invalidations: u64,
}

impl Vcpu {
    pub fn new(engine: &Arc<Engine>) -> Result<Vcpu, Error> {
        let region = LowRegion::new(REGION_SIZE)?;
        let base = region.base;
        let ctx_size = (core::mem::size_of::<Context>() as u64 + 0xFFF) & !0xFFF;
        let ctx = base as *mut Context;
        let edge_map = base + ctx_size;
        assert!(edge_map.checked_add(EDGE_MAP_SIZE as u64).is_some_and(|end| end <= 0x8000_0000));
        let ibl = [edge_map + EDGE_MAP_SIZE as u64, edge_map + EDGE_MAP_SIZE as u64 + IBL_ENTRIES * 16];
        let stub_lo = ibl[1] + IBL_ENTRIES * 16;
        let cache_lo = stub_lo + STUB_AREA;
        let mut stub_bump = Bump::new(stub_lo, cache_lo);
        let ctx_addr = ctx as u64;
        let stubs = stubs::build(ctx_addr, engine.caps.xsaveopt, &mut |a: &mut CodeAssembler, labels: &[CodeLabel]| {
            emit_into(&mut stub_bump, a, labels).expect("stub area exhausted")
        });
        let mut miss = [0u64; 2];
        for mode in [Mode::X64, Mode::X86] {
            let mut a = translate::ibl_miss_stub(ctx_addr, stubs.exit, mode);
            miss[mode as usize] = emit_into(&mut stub_bump, &mut a, &[]).expect("stub area exhausted").0;
        }
        // SAFETY: freshly committed, zeroed memory owned by `region`.
        let c = unsafe { &mut *ctx };
        c.state = CpuState::default();
        c.xsave_mask = engine.caps.xcr0;
        c.xsave.0[0..2].copy_from_slice(&0x037Fu16.to_le_bytes()); // FCW
        c.xsave.0[24..28].copy_from_slice(&0x1F80u32.to_le_bytes()); // MXCSR
        c.cache_ranges[0] = [stub_lo, base + REGION_SIZE as u64];
        c.cache_count = 1;
        c.exit_from_handler = stubs.exit_from_handler;
        c.exit_ptr = stubs.exit;
        let region = Arc::new(region);
        let shared = Arc::new(VcpuShared {
            pending: Mutex::new(Vec::new()),
            pending_flag: Default::default(),
            in_cache: Default::default(),
            exits: AtomicU64::new(0),
            links: Mutex::new(HashMap::new()),
            code_pages: Mutex::new(std::collections::BTreeSet::new()),
            unlinked: AtomicU64::new(0),
            thread: Mutex::new(None),
            ibl,
            ibl_miss: miss,
            _low: region.clone(),
            near: Mutex::new(Vec::new()),
        });
        {
            let mut list = engine.vcpus.lock().unwrap();
            list.retain(|w| w.strong_count() > 0); // forget dropped vCPUs
            list.push(Arc::downgrade(&shared));
        }
        let mut vcpu = Vcpu {
            engine: engine.clone(),
            shared,
            region,
            ctx,
            stubs,
            ibl,
            caches: vec![Bump::new(cache_lo, base + REGION_SIZE as u64)],
            near: Vec::new(),
            blocks: Vec::new(),
            by_guest: HashMap::new(),
            trap_blocks: Vec::new(),
            by_host: BTreeMap::new(),
            sites: Vec::new(),
            mode: Mode::X64,
            code_selectors: (0x23, 0x33),
            page_blocks: HashMap::new(),
            incoming: HashMap::new(),
            policy: Policy::default(),
            edge_map,
            coverage_mode: CoverageMode::Block,
            coverage_slots: HashMap::new(),
            coverage_pcs: Vec::new(),
            coverage_ranges: Vec::new(),
            coverage_slabs: Vec::new(),
            coverage_slab_size: COVERAGE_SLAB_SIZE,
            budget: None,
            hook_skip: None,
            block_resume: None,
            watch: [Vec::new(), Vec::new()],
            mem_events: Vec::new(),
            mem_data: Vec::new(),
            mem_step: None,
            mem_resume: None,
            mem_retry: None,
            unwatched: HashMap::new(),
            pending_exits: Default::default(),
            hooks: BTreeMap::new(),
            next_hook: 1,
            stoppable: false,
            // The default data selectors: no spurious flush on the first run.
            translated_selectors: CpuState::default().sel,
            stats: Stats::default(),
        };
        vcpu.reset_ibl();
        Ok(vcpu)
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

    /// The code selectors far transfers use to switch between x86 and x64 (default: Windows'
    /// 0x23 and 0x33). Any other selector in a far transfer raises #GP.
    pub fn set_code_selectors(&mut self, x86: u16, x64: u16) {
        if self.code_selectors != (x86, x64) {
            self.code_selectors = (x86, x64);
            self.flush();
        }
    }

    fn mode_for(&self, sel: u16) -> Option<Mode> {
        let (x86, x64) = self.code_selectors;
        if sel == x86 {
            Some(Mode::X86)
        } else if sel == x64 {
            Some(Mode::X64)
        } else {
            None
        }
    }

    fn cs(&self) -> u16 {
        match self.mode {
            Mode::X86 => self.code_selectors.0,
            Mode::X64 => self.code_selectors.1,
        }
    }

    /// The guest's XSAVE image (standard format), holding x87/SSE/AVX state between runs.
    pub fn xsave_area(&mut self) -> &mut [u8] {
        let n = self.engine.caps.xsave_size as usize;
        &mut self.ctx_mut().xsave.0[..n]
    }

    /// Replace a code-cache x87 FIP in the saved XSAVE image with its guest instruction address.
    /// Embedders moving this state to another vCPU must call this before copying `xsave_area`.
    pub fn normalize_fip(&mut self) {
        self.fix_saved_fip();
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

    fn stop_flag(&self) -> &AtomicU64 {
        // SAFETY: `stop` is an aligned u64 inside the context block.
        unsafe { &*(core::ptr::addr_of!((*self.ctx).stop) as *const AtomicU64) }
    }

    /// Shrink each code cache to what it holds now plus `room` bytes, for the vCPU's lifetime. For
    /// tests of what a full code cache does.
    #[doc(hidden)]
    pub fn shrink_code_caches(&mut self, room: u64) {
        for c in &mut self.caches {
            c.hi = c.hi.min(c.next + room);
        }
    }

    pub fn stop_handle(&self) -> StopHandle {
        StopHandle { region: self.region.clone(), flag: core::ptr::addr_of!(self.ctx().stop) as u64 }
    }

    fn set_policy(&mut self, f: impl FnOnce(&mut Policy)) {
        f(&mut self.policy);
        self.stats.policy_flushes += 1;
        self.flush();
    }

    fn sync_counted_policy(&mut self) {
        let counted = self.budget.is_some() || self.stoppable;
        if self.policy.counted != counted {
            self.set_policy(|p| p.counted = counted);
        }
    }

    /// Limit the next runs to exactly `n` more guest instructions (`None`: unlimited, the fast mode
    /// without per-block checks). Exhaustion returns `Exit::BudgetExhausted`.
    pub fn set_budget(&mut self, n: Option<u64>) {
        self.budget = n;
        // A new budget replaces the old charges: a block whose hook fired is charged anew.
        if let Some(r) = &mut self.block_resume {
            r.charged = 0;
            r.rebudget = true;
        }
        self.ctx_mut().remaining = 0;
        self.sync_counted_policy();
    }

    /// Instructions left in the budget, if one is set.
    pub fn budget_left(&self) -> Option<u64> {
        self.budget
    }

    /// Poll for `StopHandle::stop` at every block entry (a few instructions per block).
    pub fn set_stoppable(&mut self, on: bool) {
        self.stoppable = on;
        self.sync_counted_policy();
    }

    /// Exit with `Exit::Hook` before executing any instruction in `[start, end)`.
    pub fn add_exec_hook(&mut self, start: u64, end: u64) -> HookId {
        let id = self.next_hook;
        self.next_hook += 1;
        self.hooks.insert(id, (start, end));
        self.hooks_changed(start, end);
        HookId(id)
    }

    pub fn remove_exec_hook(&mut self, id: HookId) {
        if let Some((start, end)) = self.hooks.remove(&id.0) {
            self.hooks_changed(start, end);
        }
    }

    /// The hook set changed in `[start, end)`. Only translations of code there depend on it, so
    /// just the blocks on its pages are dropped.
    fn hooks_changed(&mut self, start: u64, end: u64) {
        self.policy.hooks = self.hooks.values().copied().collect();
        if start < end {
            self.invalidate_local(start, end);
        }
    }

    /// Exit with `Exit::Hook` before every instruction (slow).
    pub fn set_global_exec_hook(&mut self, on: bool) {
        if self.policy.global_hook != on {
            self.set_policy(|p| p.global_hook = on);
        }
    }

    /// Exit with `Exit::Block` when a guest block reaches its entry, after its stop, budget and
    /// source checks (and after an execution hook at its first instruction): a block those checks
    /// stop or cut short is reported once it gets past them. The embedder may still redirect `rip`
    /// or stop before the block's body runs.
    pub fn set_block_hook(&mut self, on: bool) {
        if self.policy.block_hook != on {
            self.set_policy(|p| p.block_hook = on);
        }
    }

    /// Select inline coverage instrumentation mode (`Block` or `Edge`).
    pub fn set_coverage_mode(&mut self, mode: CoverageMode) {
        if self.coverage_mode != mode {
            self.coverage_mode = mode;
            self.clear_coverage_hits();
            self.set_policy(|p| p.coverage_mode = mode);
        }
    }

    pub fn coverage_mode(&self) -> CoverageMode {
        self.coverage_mode
    }

    /// Reset the previous-location hash used by inline edge coverage (e.g. on thread switches or
    /// snapshot restores) so consecutive executions do not form spurious cross-context edges.
    pub fn reset_coverage_prev_loc(&mut self) {
        self.ctx_mut().prev_loc = 0;
    }

    /// Clear all recorded inline coverage hits and reset `prev_loc`.
    pub fn clear_coverage_hits(&mut self) {
        self.ctx_mut().prev_loc = 0;
        // SAFETY: `edge_map` is owned by `self.region` and `EDGE_MAP_SIZE` bytes long.
        unsafe { core::ptr::write_bytes(self.edge_map as *mut u8, 0, EDGE_MAP_SIZE) };
        for (slab, pcs) in self.coverage_slabs.iter().zip(self.coverage_pcs.chunks(self.coverage_slab_size)) {
            // SAFETY: each slab holds at least `pcs.len()` bytes.
            unsafe { core::ptr::write_bytes(slab.base as *mut u8, 0, pcs.len()) };
        }
    }

    /// Instrument block entries within half-open guest address ranges without exiting to the host.
    pub fn set_coverage_ranges(&mut self, ranges: &[(u64, u64)]) {
        if self.coverage_ranges != ranges {
            self.ctx_mut().prev_loc = 0;
            if self.coverage_mode == CoverageMode::Edge {
                if ranges.is_empty() {
                    unsafe { core::ptr::write_bytes(self.edge_map as *mut u8, 0, EDGE_MAP_SIZE) };
                }
            } else {
                for (&pc, &slot) in &self.coverage_slots {
                    if !ranges.iter().any(|&(start, end)| pc >= start && pc < end) {
                        unsafe { *(slot as *mut u8) = 0 };
                    }
                }
            }
            self.coverage_ranges.clear();
            self.coverage_ranges.extend_from_slice(ranges);
            self.set_policy(|p| p.coverage_ranges = ranges.to_vec());
        }
    }

    pub fn coverage_slot_count(&self) -> usize {
        match self.coverage_mode {
            CoverageMode::Block => self.coverage_pcs.len(),
            CoverageMode::Edge => EDGE_MAP_SIZE,
        }
    }

    /// Return distinct block addresses (in `Block` mode) or bucketed edge feature IDs
    /// `((edge_idx << 3) | afl_bucket)` (in `Edge` mode) hit since the previous drain, and rearm.
    pub fn take_coverage_hits(&mut self) -> Vec<u64> {
        match self.coverage_mode {
            CoverageMode::Block => {
                let mut hits = Vec::new();
                self.drain_block_hits(|pc| hits.push(pc));
                hits.sort_unstable();
                hits
            }
            CoverageMode::Edge => {
                let mut hits = Vec::new();
                self.drain_edge_hits(|feature| hits.push(feature));
                hits
            }
        }
    }

    /// Drain recorded coverage hits directly into `out`, returning the number written.
    /// Caller must provide `out.len() >= self.coverage_slot_count()`.
    pub fn take_coverage_hits_into(&mut self, out: &mut [u64]) -> usize {
        assert!(out.len() >= self.coverage_slot_count());
        match self.coverage_mode {
            CoverageMode::Block => {
                let mut count = 0;
                self.drain_block_hits(|pc| {
                    out[count] = pc;
                    count += 1;
                });
                out[..count].sort_unstable();
                count
            }
            CoverageMode::Edge => {
                let mut count = 0usize;
                self.drain_edge_hits(|feature| {
                    out[count] = feature;
                    count += 1;
                });
                count
            }
        }
    }

    fn drain_block_hits(&mut self, mut emit: impl FnMut(u64)) {
        for (slab, pcs) in self
            .coverage_slabs
            .iter()
            .zip(self.coverage_pcs.chunks(self.coverage_slab_size))
        {
            // SAFETY: every PC has a byte slot in its corresponding slab, owned by this vCPU.
            let bytes = unsafe { core::slice::from_raw_parts_mut(slab.base as *mut u8, pcs.len()) };
            for (&pc, byte) in pcs.iter().zip(bytes) {
                if *byte != 0 {
                    emit(pc);
                    *byte = 0;
                }
            }
        }
    }

    fn drain_edge_hits(&mut self, mut emit: impl FnMut(u64)) {
        self.ctx_mut().prev_loc = 0;
        // SAFETY: `edge_map` is 8-byte aligned and `EDGE_MAP_SIZE` (128 KiB) bytes long.
        let words = unsafe { core::slice::from_raw_parts_mut(self.edge_map as *mut u64, EDGE_MAP_SIZE / 8) };
        for (wi, slot) in words.iter_mut().enumerate() {
            let w = *slot;
            if w == 0 {
                continue;
            }
            *slot = 0;
            let base_edge = (wi * 8) as u64;
            let bytes = w.to_le_bytes();
            for (bi, &c) in bytes.iter().enumerate() {
                if c != 0 {
                    emit(((base_edge + bi as u64) << 3) | afl_hit_bucket(c));
                }
            }
        }
    }

    /// Make `insn` exit with `Exit::Trap` instead of executing natively.
    pub fn set_trap(&mut self, insn: TrapInsn, on: bool) {
        if self.policy.traps.contains(&insn) == on {
            return;
        }
        // Only blocks containing such an instruction translate differently.
        self.policy.traps.retain(|&t| t != insn);
        if on {
            self.policy.traps.push(insn);
        }
        for id in core::mem::take(&mut self.trap_blocks) {
            self.kill_block(id);
        }
    }

    fn reset_ibl(&mut self) {
        self.shared.reset_ibl();
        self.shared.links.lock().unwrap().clear();
    }

    /// The x87 FIP in the saved guest state may point into code about to be dropped: map it back
    /// to the guest PC first (XRSTOR then reloads the guest address, and guest state saves report
    /// it unchanged).
    fn fix_saved_fip(&mut self) {
        let x = &self.ctx().xsave.0;
        if x[512] & 1 == 0 {
            return; // x87 state in its init configuration
        }
        let fip = u64::from_le_bytes(x[8..16].try_into().unwrap());
        let n = self.ctx().cache_count as usize;
        if !self.ctx().cache_ranges[..n].iter().any(|&[lo, hi]| fip >= lo && fip < hi) {
            return;
        }
        let guest = self.block_at_host(fip).and_then(|b| b.meta_at(fip)).map_or(0, |m| m.guest_pc);
        self.ctx_mut().xsave.0[8..16].copy_from_slice(&guest.to_le_bytes());
    }

    /// Drop every translation.
    pub fn flush(&mut self) {
        self.fix_saved_fip();
        self.shared.code_pages.lock().unwrap().clear();
        self.page_blocks.clear();
        self.incoming.clear();
        self.blocks.clear();
        self.unwatched.clear();
        self.by_guest.clear();
        self.trap_blocks.clear();
        self.by_host.clear();
        self.sites.clear();
        for (i, c) in self.caches.iter_mut().enumerate() {
            self.stats.flushed_cache_bytes[i] = c.next - c.lo;
            c.reset();
        }
        self.reset_ibl();
        self.stats.cache_flushes += 1;
    }

    fn lookup_or_translate(&mut self, pc: u64, mode: Mode) -> Result<u64, Exit> {
        if let Some(&b) = self.by_guest.get(&(pc, mode)) {
            // (Re)install the IBL entry: it may have been reset or taken by a colliding block.
            let e = (self.shared.ibl[mode as usize] + (pc & 0xFFFF) * 8) as *mut u64;
            // SAFETY: the table lies in our low region; we are in the dispatcher.
            unsafe { *e = self.blocks[b].start };
            return Ok(self.blocks[b].host);
        }
        self.translate_block(pc, mode, None)
    }

    /// Translate a block. `temp` blocks (a hook-skipping block, or a budget tail limited to
    /// `max_insns`) run once: they are not entered in the lookup or IBL tables.
    /// The code cache for a block at `pc`: one whose whole range is within +-1.5 GiB of `pc`, so
    /// typical RIP-relative operands of that code stay in reach.
    fn cache_for(&mut self, pc: u64, mode: Mode) -> usize {
        const REACH: u64 = 3 << 29; // 1.5 GiB
        let near = |b: &Bump| pc.abs_diff(b.lo) < REACH && pc.abs_diff(b.hi) < REACH;
        if mode == Mode::X86 || near(&self.caches[0]) {
            return 0;
        }
        if let Some(i) = self.caches.iter().position(near) {
            return i;
        }
        if self.caches.len() < MAX_CACHE_REGIONS {
            if let Ok(r) = NearRegion::new(pc, NEAR_REGION_SIZE) {
                let (lo, hi) = (r.base, r.base + r.size as u64);
                let r = Arc::new(r);
                self.shared.near.lock().unwrap().push(r.clone());
                self.near.push(r);
                self.caches.push(Bump::new(lo, hi));
                let i = self.caches.len() - 1;
                let c = self.ctx_mut();
                c.cache_ranges[i] = [lo, hi];
                c.cache_count = (i + 1) as u64;
                return i;
            }
        }
        0 // RIP-relative operands out of reach report Unsupported
    }

    fn block_coverage_slot(&mut self, pc: u64) -> Result<u64, Exit> {
        if let Some(&slot) = self.coverage_slots.get(&pc) {
            return Ok(slot);
        }
        let index = self.coverage_pcs.len();
        if index.is_multiple_of(self.coverage_slab_size) {
            let slab = LowRegion::new(self.coverage_slab_size).map_err(|_| Exit::Unsupported {
                pc,
                reason: "coverage slot allocation failed",
            })?;
            assert!(slab
                .base
                .checked_add(slab.size as u64)
                .is_some_and(|end| end <= 0x8000_0000));
            self.coverage_slabs.push(slab);
        }
        let slot = self.coverage_slabs[index / self.coverage_slab_size].base
            + (index % self.coverage_slab_size) as u64;
        self.coverage_slots.insert(pc, slot);
        self.coverage_pcs.push(pc);
        Ok(slot)
    }

    fn translate_block(&mut self, pc: u64, mode: Mode, temp: Option<Temp>) -> Result<u64, Exit> {
        let mut retried = false;
        let ci = self.cache_for(pc, mode);
        let page = pc & !(PAGE - 1);
        loop {
            // Before reading the source or its protection, and again after a flush cleared them:
            // see `Engine::invalidate`. A block stays within its page plus at most one instruction
            // into the next.
            {
                let mut pages = self.shared.code_pages.lock().unwrap();
                pages.insert(page);
                pages.insert(page + PAGE);
            }
            // A block from guest-writable code (or reaching into it) checks its own source.
            let checked = self.engine.is_unprotected_code(page) || self.engine.is_unprotected_code(page + PAGE);
            let engine = self.engine.clone();
            let coverage = if self.coverage_ranges.iter().any(|&(start, end)| pc >= start && pc < end) {
                match self.coverage_mode {
                    CoverageMode::Block => Some(CoverageTarget::Block),
                    CoverageMode::Edge => Some(CoverageTarget::Edge {
                        map_base: self.edge_map,
                        cur_loc: edge_block_id(pc),
                    }),
                }
            } else {
                None
            };
            let exec = move |a: u64, l: u64| engine.is_executable(a, l);
            let env = Env {
                ctx: self.ctx as u64,
                exit_stub: self.stubs.exit,
                ibl_table: self.ibl[mode as usize],
                cache_lo: self.caches[ci].lo,
                cache_hi: self.caches[ci].hi,
                executable: &exec,
                first_site: self.sites.len(),
                policy: &self.policy,
                coverage,
                skip_hook_at: temp.filter(|t| t.skip_hook).map(|_| pc),
                skip_block_hook: temp.is_some_and(|t| t.skip_block_hook),
                skip_mem_at: temp.filter(|t| t.skip_mem).map(|_| pc),
                step: temp.is_some_and(|t| t.step),
                max_insns: temp.map_or(translate::MAX_BLOCK_INSNS, |t| t.max_insns),
                selectors: {
                    let mut s = self.translated_selectors;
                    s[1] = match mode {
                        Mode::X86 => self.code_selectors.0,
                        Mode::X64 => self.code_selectors.1,
                    };
                    s
                },
                checked,
            };
            let host_ip = (self.caches[ci].next + 15) & !15;
            let mut out = translate::translate(&env, pc, mode, host_ip)?;
            if checked {
                self.stats.checked_blocks_translated += 1;
            }
            let previous_next = self.caches[ci].next;
            let Some(host) = self.caches[ci].alloc(out.code.len(), 16) else {
                if retried {
                    return Err(Exit::Unsupported { pc, reason: "block larger than the code cache" });
                }
                self.stats.full_cache_flushes[ci] += 1;
                self.flush();
                retried = true;
                continue;
            };
            debug_assert_eq!(host, host_ip);
            if let Some(offset) = out.coverage_slot_offset {
                let slot = match self.block_coverage_slot(pc) {
                    Ok(slot) => slot,
                    Err(exit) => {
                        self.caches[ci].next = previous_next;
                        return Err(exit);
                    }
                };
                out.code[offset..offset + 4].copy_from_slice(&(slot as u32).to_le_bytes());
            }
            // SAFETY: freshly allocated cache memory.
            unsafe { core::ptr::copy_nonoverlapping(out.code.as_ptr(), host as *mut u8, out.code.len()) };
            memory::flush_icache(host, out.code.len());
            let n = out.guest_pcs.len();
            for mut s in out.sites {
                if s.patch != 0 {
                    s.patch += host;
                }
                if let SiteKind::Budget { n: bn, .. } = &mut s.kind {
                    *bn = n;
                }
                if let SiteKind::BlockHook { body, .. } = &mut s.kind {
                    *body += host;
                }
                self.sites.push(s);
            }
            let id = self.blocks.len();
            self.stats.blocks_translated += 1;
            self.stats.guest_insns_translated += out.guest_pcs.len() as u64;
            self.blocks.push(Block {
                guest_pc: pc,
                mode,
                start: host,
                host: host + u64::from(out.entry_offset),
                size: out.code.len() as u32,
                offsets: out.offsets,
                metas: out.metas,
                guest_pcs: out.guest_pcs,
                counted: out.counted,
                dead: false,
                source_end: out.source_end,
                snapshot: out.snapshot,
            });
            self.by_host.insert(host, id);
            if out.trappable {
                self.trap_blocks.push(id);
            }
            {
                let b = &self.blocks[id];
                // Exactly the pages the decoded source bytes touch.
                let first = pc & !(PAGE - 1);
                let last = if b.source_end > pc { b.source_end - 1 } else { pc };
                let mut page = first;
                while page <= last {
                    self.page_blocks.entry(page).or_default().push(id);
                    page += PAGE;
                }
            }
            if temp.is_none() {
                self.by_guest.insert((pc, mode), id);
                // IBL entry for the low 16 bits of the guest pc: the block's checking prologue.
                let e = self.ibl[mode as usize] + (pc & 0xFFFF) * 8;
                unsafe { *(e as *mut u64) = host };
            }
            return Ok(host + u64::from(out.entry_offset));
        }
    }

    fn unwatched_continuation(&mut self, key: (u64, Mode, bool, usize), temp: Temp) -> Result<u64, Exit> {
        if let Some(&id) = self.unwatched.get(&key) {
            if !self.blocks[id].dead {
                self.stats.unwatched_reused += 1;
                return Ok(self.blocks[id].host);
            }
        }
        let host = self.translate_block(key.0, key.1, Some(temp))?;
        self.stats.unwatched_translated += 1;
        self.unwatched.insert(key, self.blocks.len() - 1);
        Ok(host)
    }

    /// A checked block's source still matches its snapshot: its entry check ran before its block
    /// hook, and the guest may have changed the code while the hook ran.
    fn source_unchanged(&self, id: usize) -> bool {
        let b = &self.blocks[id];
        if b.snapshot.is_empty() {
            return true;
        }
        self.engine.source_matches(b.guest_pc, &b.snapshot)
    }

    fn block_id_at_host(&self, host_pc: u64) -> Option<usize> {
        let (_, &b) = self.by_host.range(..=host_pc).next_back()?;
        let blk = &self.blocks[b];
        (host_pc < blk.start + u64::from(blk.size)).then_some(b)
    }

    /// Apply queued code changes: drop exactly the translations with code in the changed ranges.
    fn drain_invalidations(&mut self) {
        if !self.shared.pending_flag.load(Ordering::SeqCst) {
            return;
        }
        let pending = {
            let mut q = self.shared.pending.lock().unwrap();
            self.shared.pending_flag.store(false, Ordering::SeqCst);
            core::mem::take(&mut *q)
        };
        if pending.iter().any(Option::is_none) {
            self.stats.invalidate_all_flushes += 1;
            self.flush();
            return;
        }
        for (lo, hi) in pending.into_iter().flatten() {
            self.invalidate_local(lo, hi);
        }
    }

    /// Drop this vCPU's blocks with code in `[lo, hi)`: a failed source check is this vCPU's own (every
    /// vCPU checks the code it runs).
    fn invalidate_local(&mut self, lo: u64, hi: u64) {
        let first = lo & !(PAGE - 1);
        let hi = hi.max(lo.saturating_add(1));
        if (hi - first) / PAGE > self.page_blocks.len() as u64 {
            // A range wider than what is cached: visit the cached pages instead of the range's.
            let pages: Vec<u64> = self.page_blocks.keys().copied().filter(|&p| p >= first && p < hi).collect();
            for page in pages {
                for id in self.page_blocks.remove(&page).unwrap_or_default() {
                    self.kill_block(id);
                }
            }
            return;
        }
        let mut page = first;
        while page < hi {
            for id in self.page_blocks.remove(&page).unwrap_or_default() {
                self.kill_block(id);
            }
            let Some(next) = page.checked_add(PAGE) else { break };
            page = next;
        }
    }

    /// Make a block unreachable: out of the lookup and IBL tables, and every link into it restored
    /// to its dispatcher stub. Its code stays in place (it may be on the stack of execution right
    /// now) until the next full flush.
    fn kill_block(&mut self, id: usize) {
        if self.blocks[id].dead {
            return;
        }
        // The saved x87 FIP may point into this block: map it to the guest PC while we can.
        self.fix_saved_fip();
        let (pc, mode, start) = (self.blocks[id].guest_pc, self.blocks[id].mode, self.blocks[id].start);
        self.blocks[id].dead = true;
        self.stats.blocks_invalidated += 1;
        if self.by_guest.get(&(pc, mode)) == Some(&id) {
            self.by_guest.remove(&(pc, mode));
        }
        let e = (self.shared.ibl[mode as usize] + (pc & 0xFFFF) * 8) as *mut u64;
        // SAFETY: the table lies in our low region; we are in the dispatcher.
        unsafe {
            if *e == start {
                *e = self.shared.ibl_miss[mode as usize];
            }
        }
        let mut links = self.shared.links.lock().unwrap();
        for site in self.incoming.remove(&id).unwrap_or_default() {
            let s = self.sites[site];
            links.remove(&s.patch);
            if let Some(orig) = s.orig {
                // SAFETY: a link rel32 in our cache; this thread is in the dispatcher.
                unsafe { core::ptr::write_unaligned(s.patch as *mut i32, orig) };
                memory::flush_icache(s.patch, 4);
            }
        }
    }

    fn block_at_host(&self, host_pc: u64) -> Option<&Block> {
        let (_, &b) = self.by_host.range(..=host_pc).next_back()?;
        let blk = &self.blocks[b];
        (host_pc < blk.start + u64::from(blk.size)).then_some(blk)
    }

    fn patch(&mut self, site: usize, target_host: u64) {
        let p = self.sites[site].patch;
        let Ok(rel) = i32::try_from(target_host as i64 - (p as i64 + 4)) else {
            return; // a different cache region out of rel32 reach: keep going through the dispatcher
        };
        // Our own thread is in the dispatcher, so nothing executes this jump right now. Record the
        // original (stub) displacement so other threads can unlink it again.
        let mut links = self.shared.links.lock().unwrap();
        // SAFETY: `p` is the rel32 field of a link jump inside our cache.
        let original = unsafe { core::ptr::read_unaligned(p as *const i32) };
        if self.sites[site].orig.is_none() {
            self.sites[site].orig = Some(original);
        }
        links.entry(p).or_insert(original);
        unsafe { core::ptr::write_unaligned(p as *mut i32, rel) };
        drop(links);
        if let Some(target) = self.block_id_at_host(target_host) {
            self.incoming.entry(target).or_default().insert(site);
        }
        memory::flush_icache(p, 4);
        self.stats.links_patched += 1;
    }

    /// Run until the guest needs the embedder.
    /// On Windows, guest alignment checking (RFLAGS.AC) returns `Exit::Unsupported`.
    pub fn run(&mut self) -> Exit {
        let shared = self.shared.clone();
        let _thread = ThreadRegistration::new(&shared);
        self.mem_events.clear();
        self.mem_data.clear();
        let exit = self.run_inner();
        // A watched instruction still pending: report what of it completed, or drop it.
        let exit = self.mem_step_abandoned(exit);
        self.stats.unlinked_by_peers = self.shared.unlinked.load(Ordering::Relaxed);
        // Unspent budget of the current chunk goes back to the total.
        let chunk = self.chunk();
        if let Some(left) = self.budget.as_mut() {
            *left += chunk.max(0) as u64;
            self.ctx_mut().remaining = 0;
        }
        exit
    }

    fn chunk(&self) -> i32 {
        self.ctx().remaining as u32 as i32
    }

    fn set_chunk(&mut self, v: i32) {
        self.ctx_mut().remaining = u64::from(v as u32);
    }

    /// Move budget from the total into the per-block chunk counter. Without a budget (stoppable
    /// mode only) the chunk is simply kept large.
    fn refill(&mut self) {
        match self.budget.as_mut() {
            Some(left) => {
                let take = (*left).min(CHUNK);
                *left -= take;
                let c = self.chunk() + take as i32;
                self.set_chunk(c);
            }
            None => self.set_chunk(CHUNK as i32),
        }
    }

    /// Give back budget charged for instructions that did not retire.
    fn refund(&mut self, n: usize) {
        if self.budget.is_some() {
            let c = self.chunk() + n as i32;
            self.set_chunk(c);
        }
    }

    fn run_inner(&mut self) -> Exit {
        self.refill();
        let mut temp: Option<Temp> = None;
        // After an `Exit::Memory`: continue after the instruction, in the rest of its block.
        if let Some(r) = self.mem_resume.take() {
            if (self.state().rip, self.mode) == (r.pc, r.mode) {
                self.state_mut().rip = r.next;
                if r.next == r.pc {
                    // A partly done instruction continues at its own address, watched again,
                    // without firing its hooks again.
                    temp = Some(Temp { skip_hook: true, skip_block_hook: r.reported, ..Temp::new(r.cont + 1) });
                } else if r.cont > 0 {
                    temp = Some(Temp { skip_block_hook: r.reported, ..Temp::new(r.cont) });
                }
            }
        }
        // Exits the completed watched instruction still owes (a segment load, its single-step
        // trap), wherever execution continues.
        if let Some(e) = self.pending_exits.pop_front() {
            return match e {
                Exit::SingleStep { pc, .. } => Exit::SingleStep { pc, next: self.state().rip },
                e => e,
            };
        }
        loop {
            // A watched instruction between steps: at its address it (still) has to run (a fault
            // was recovered, or a REP iteration is next); elsewhere the dispatcher completed it.
            if let Some(step) = &self.mem_step {
                if !temp.is_some_and(|t| t.step) {
                    if (self.state().rip, self.mode) == (step.pc, step.mode) {
                        temp = Some(memwatch::step_temp());
                    } else {
                        match self.mem_step_done(false) {
                            MemNext::Exit(e) => return e,
                            MemNext::Continue(t) => temp = t,
                        }
                    }
                }
            }
            self.drain_invalidations();
            if self.stop_flag().swap(0, Ordering::AcqRel) != 0 {
                return Exit::Stopped;
            }
            // An exhausted budget wins over anything the next instruction would do (hook exits
            // included, which aren't charged themselves). A block whose hook fired was already
            // charged.
            let (rip, cur_mode) = (self.state().rip, self.mode);
            let resuming = self.block_resume.is_some_and(|r| !r.rebudget && (r.pc, r.mode) == (rip, cur_mode));
            if !resuming && self.budget == Some(0) && self.chunk() <= 0 {
                return Exit::BudgetExhausted;
            }
            // Windows' exception dispatcher can fault on AC before VEH receives control.
            #[cfg(windows)]
            if self.state().rflags & (1 << 18) != 0 {
                return Exit::Unsupported { pc: rip, reason: "alignment checking is unsupported on Windows" };
            }
            // Selector reads are translation-time constants: retranslate when they change. CS
            // follows from the mode, which translations are keyed by.
            let mut sel = self.state().sel;
            sel[1] = self.translated_selectors[1];
            if sel != self.translated_selectors {
                self.stats.selector_flushes += 1;
                self.flush();
                self.translated_selectors = sel;
            }
            // Virtual TF: the host never single-steps cache code. A set TF selects single-step
            // translation, and every instruction completed through the dispatcher reports a trap.
            let tf = self.state().rflags & TF != 0;
            if tf != self.policy.single_step {
                self.set_policy(|p| p.single_step = tf);
            }
            let pc = self.state().rip;
            let mode = self.mode;
            if let Some((skip_pc, skip_mode, reported)) = self.hook_skip.take() {
                if (skip_pc, skip_mode) == (pc, mode) {
                    temp = Some(Temp {
                        skip_hook: true,
                        skip_block_hook: reported,
                        ..Temp::new(temp.map_or(translate::MAX_BLOCK_INSNS, |t| t.max_insns))
                    });
                }
            }
            let mut unwatched = None;
            if let Some(r) = self.mem_retry.take() {
                if (r.pc, r.mode) == (pc, mode) {
                    temp = Some(Temp { skip_hook: true, skip_block_hook: r.reported, skip_mem: r.skip_mem, ..Temp::new(r.cont + 1) });
                    if r.skip_mem {
                        unwatched = Some((pc, mode, r.reported, r.cont + 1));
                    }
                }
            }
            // After a block hook: continue into the block, unless the hook moved `rip`, replaced the
            // budget, or the block is gone (then its charge is given back; the same block runs
            // without its hook again, through its budget check).
            let retry_resume = self.block_resume;
            let mut resume_at = None;
            if let Some(r) = self.block_resume.take() {
                let here = (r.pc, r.mode) == (pc, mode);
                if here && !r.rebudget && r.flushes == self.stats.cache_flushes && !self.blocks[r.block].dead && self.source_unchanged(r.block) {
                    resume_at = Some(r.body);
                } else {
                    self.refund(r.charged);
                    if here {
                        temp = Some(Temp { skip_hook: r.after_hook, skip_block_hook: true, ..Temp::new(r.max_insns) });
                    }
                }
            }
            // If the cache-entry handshake bails, the same temporary translation is wanted again.
            let retry_temp = temp;
            let host = match (resume_at, temp.take()) {
                (Some(body), _) => Ok(body),
                (None, Some(t)) => match unwatched {
                    Some(key) => self.unwatched_continuation(key, t),
                    None => self.translate_block(pc, mode, Some(t)),
                },
                (None, None) => self.lookup_or_translate(pc, mode),
            };
            let host = match host {
                Ok(h) => h,
                Err(e) => return self.deliver(e),
            };
            self.stats.dispatcher_entries += 1;
            let enter = match mode {
                Mode::X64 => {
                    self.ctx_mut().host_target = host;
                    self.stubs.enter
                }
                Mode::X86 => {
                    // The host's native compatibility-mode selector, not the guest-visible one.
                    self.ctx_mut().far_ptr = host | (u64::from(HOST_CS32) << 32);
                    self.stubs.enter32
                }
            };
            // Handshake with invalidators: announce we're entering the cache, then make sure no
            // invalidation slipped in after our last drain (else go drain it first).
            self.shared.in_cache.store(true, Ordering::SeqCst);
            let me = thread_token();
            if self.shared.pending_flag.load(Ordering::SeqCst) || self.engine.epoch_blocks(me) {
                self.shared.in_cache.store(false, Ordering::SeqCst);
                // A peer runs a watched instruction: wait until it is done.
                while self.engine.epoch_blocks(me) {
                    std::thread::yield_now();
                }
                self.shared.exits.fetch_add(1, Ordering::SeqCst);
                temp = retry_temp;
                if resume_at.is_some() {
                    self.block_resume = retry_resume;
                }
                continue;
            }
            self.state_mut().rflags &= !TF;
            let reason = {
                let _cur = veh::enter(self.ctx);
                // SAFETY: the enter stubs follow the Win64 ABI and return through an exit stub.
                let f: extern "win64" fn() -> u64 = unsafe { core::mem::transmute(enter as usize) };
                f()
            };
            self.shared.in_cache.store(false, Ordering::SeqCst);
            self.shared.exits.fetch_add(1, Ordering::SeqCst);
            if tf {
                self.state_mut().rflags |= TF;
            }
            // The trap after an instruction that completed while TF was set.
            let step = |s: &Self| Exit::SingleStep { pc, next: s.state().rip };
            let site = (reason >> 8) as usize;
            match reason & 0xFF {
                reason::LINK => {
                    self.stats.link_exits += 1;
                    let SiteKind::Link { target } = self.sites[site].kind else { unreachable!("LINK reason on a non-link site") };
                    let site_mode = self.sites[site].mode;
                    self.state_mut().rip = target;
                    if self.mem_step.is_some() {
                        match self.mem_step_done(tf) {
                            MemNext::Exit(e) => return e,
                            MemNext::Continue(t) => {
                                temp = t;
                                continue;
                            }
                        }
                    }
                    // Link only if the target can be translated; otherwise the next loop iteration
                    // reports the exit at `target`. A flush while translating invalidates `site`.
                    if tf {
                        return step(self);
                    }
                    let flushes = self.stats.cache_flushes;
                    if let Ok(h) = self.lookup_or_translate(target, site_mode) {
                        if self.stats.cache_flushes == flushes {
                            self.patch(site, h);
                        }
                    }
                }
                reason::IBL_MISS => {
                    self.stats.ibl_misses += 1;
                    let t = self.ctx().ibl_target;
                    self.state_mut().rip = t;
                    if self.mem_step.is_some() {
                        match self.mem_step_done(tf) {
                            MemNext::Exit(e) => return e,
                            MemNext::Continue(t) => {
                                temp = t;
                                continue;
                            }
                        }
                    }
                    if tf {
                        return step(self);
                    }
                }
                reason::SITE => {
                    self.stats.site_exits += 1;
                    match self.sites[site].kind {
                        SiteKind::Exit { exit, resume } => {
                            self.state_mut().rip = resume;
                            match exit {
                                // The instruction did not execute.
                                Exit::Unsupported { .. } => self.refund(1),
                                Exit::Hook { pc } => {
                                    let reported = retry_temp.is_some_and(|t| t.skip_block_hook);
                                    self.hook_skip = Some((pc, self.mode, reported));
                                }
                                _ => {}
                            }
                            return self.deliver(exit);
                        }
                        SiteKind::SegLoad { ins } => {
                            self.state_mut().rip = ins.ip();
                            match self.segment_load(&ins) {
                                Err(fault) => {
                                    self.refund(1);
                                    return self.deliver(Exit::Fault { pc: ins.ip(), fault });
                                }
                                Ok(Some(exit)) => return exit,
                                Ok(None) if tf => return step(self),
                                Ok(None) => {}
                            }
                        }
                        SiteKind::FipFixup { ins } => {
                            // The instruction itself already executed (and was charged).
                            self.fix_fip(&ins);
                            self.state_mut().rip = ins.next_ip();
                            if tf {
                                return step(self);
                            }
                        }
                        SiteKind::Flags { ins } => {
                            self.state_mut().rip = ins.ip();
                            if let Err(fault) = self.flags_insn(&ins) {
                                self.refund(1);
                                return self.deliver(Exit::Fault { pc: ins.ip(), fault });
                            }
                            // popf that sets TF traps only after the *next* instruction.
                            if tf {
                                return step(self);
                            }
                        }
                        SiteKind::Far { ins } => {
                            self.state_mut().rip = ins.ip();
                            if let Err(fault) = self.far_transfer(&ins) {
                                self.refund(1);
                                return self.deliver(Exit::Fault { pc: ins.ip(), fault });
                            }
                            self.stats.far_transfers += 1;
                            if tf {
                                return step(self);
                            }
                        }
                        SiteKind::BlockHook { pc, size, insns, body } => {
                            self.state_mut().rip = pc;
                            self.stats.block_hook_exits += 1;
                            let block = self.block_id_at_host(body).expect("block hook outside its block");
                            self.block_resume = Some(BlockResume {
                                pc,
                                mode: self.sites[site].mode,
                                body,
                                block,
                                charged: if self.blocks[block].counted { insns as usize } else { 0 },
                                rebudget: false,
                                after_hook: retry_temp.is_some_and(|t| t.skip_hook),
                                flushes: self.stats.cache_flushes,
                                max_insns: retry_temp.map_or(translate::MAX_BLOCK_INSNS, |t| t.max_insns),
                            });
                            return Exit::Block { pc, size, insns };
                        }
                        SiteKind::MemWatch { ins, tail, cont, reported } => {
                            self.state_mut().rip = ins.ip();
                            // Nothing from `ins` on has run.
                            self.refund(tail);
                            self.stats.mem_watch_exits += 1;
                            match self.mem_watch(ins, cont, reported) {
                                MemNext::Exit(e) => return e,
                                MemNext::Continue(t) => temp = t,
                            }
                        }
                        SiteKind::Stop { pc } => {
                            self.state_mut().rip = pc;
                            self.stop_flag().store(0, Ordering::Release);
                            return Exit::Stopped;
                        }
                        SiteKind::Budget { pc, n: need } => {
                            // The check already refunded this block's charge.
                            self.state_mut().rip = pc;
                            if self.budget.is_none() {
                                self.refill();
                                continue;
                            }
                            let left = self.budget.unwrap_or(0) + self.chunk().max(0) as u64;
                            if left == 0 {
                                return Exit::BudgetExhausted;
                            }
                            // Pool everything into the chunk; a block that doesn't fit gets a tail
                            // translation limited to exactly what is left.
                            self.budget = Some(left);
                            self.set_chunk(0);
                            self.refill();
                            if (left as usize) < need {
                                // Hooks that already fired for this block don't fire again.
                                temp = Some(Temp {
                                    skip_hook: retry_temp.is_some_and(|t| t.skip_hook),
                                    skip_block_hook: retry_temp.is_some_and(|t| t.skip_block_hook),
                                    // The first instruction's watch check already ran, too.
                                    skip_mem: retry_temp.is_some_and(|t| t.skip_mem),
                                    step: retry_temp.is_some_and(|t| t.step),
                                    ..Temp::new(left as usize)
                                });
                            }
                        }
                        SiteKind::CheckFail { pc, lo, hi, entry, tail } => {
                            // The block's source changed under it: drop the blocks on those bytes and
                            // continue at `pc` (nothing after the check point has run).
                            self.invalidate_local(lo, hi);
                            self.state_mut().rip = pc;
                            if self.mem_step.is_some() {
                                if entry {
                                    // The watched instruction's code changed before it ran: check
                                    // it again.
                                    let step = self.mem_step.take().expect("a memory step");
                                    self.mem_events.clear();
                                    self.mem_data.clear();
                                    self.mem_retry =
                                        Some(MemRetry { pc: step.pc, mode: step.mode, cont: step.cont, reported: step.reported, skip_mem: false });
                                    continue;
                                }
                                // It retired (its store changed code): report it once.
                                self.stats.post_store_check_exits += 1;
                                self.refund(tail);
                                match self.mem_step_done(tf) {
                                    MemNext::Exit(e) => return e,
                                    MemNext::Continue(t) => {
                                        temp = t;
                                        continue;
                                    }
                                }
                            }
                            if entry {
                                // Before the budget charge and before any guest instruction: just
                                // retranslate (no single-step completed).
                                self.stats.entry_check_mismatches += 1;
                            } else {
                                // The store retired; the rest of the charged block didn't run.
                                self.stats.post_store_check_exits += 1;
                                self.refund(tail);
                                if tf {
                                    return step(self);
                                }
                            }
                        }
                        SiteKind::Link { .. } => unreachable!("SITE reason on a link site"),
                    }
                }
                reason::FAULT => {
                    self.stats.fault_exits += 1;
                    return self.recover_fault();
                }
                r => panic!("umi: corrupt exit reason {r:#x}"),
            }
        }
    }

    /// After a native x87 environment/state save: replace the FIP it stored, a code-cache address,
    /// with the guest PC of that x87 instruction. Leaves the area alone if FIP isn't in the cache.
    fn fix_fip(&mut self, ins: &Instruction) {
        use iced_x86::Mnemonic::*;
        let Ok(area) = self.effective_address(ins) else { return };
        // Where the guest's instruction stored FIP, and how wide: the 14/94-byte (16-bit operand)
        // layouts at +6 as u16, the 28/108-byte layouts at +12 as u32, the FXSAVE legacy region (also
        // the start of XSAVE areas) at +8, 64-bit with REX.W.
        let (off, width) = match ins.memory_size() {
            MemorySize::FpuEnv14 | MemorySize::FpuState94 => (6u64, 2usize),
            MemorySize::FpuEnv28 | MemorySize::FpuState108 => (12, 4),
            _ => match ins.mnemonic() {
                Fxsave64 | Xsave64 | Xsaveopt64 | Xsavec64 | Xsaves64 => (8, 8),
                _ => (8, 4),
            },
        };
        // FXSAVE/XSAVE forms: only where the hardware stores FIP there at all (our own scratch
        // FXSAVE tells: AMD only does with an exception pending), so the native result stays.
        // FNSTENV/FNSAVE always store it.
        let fx_form = !matches!(ins.memory_size(), MemorySize::FpuEnv14 | MemorySize::FpuState94 | MemorySize::FpuEnv28 | MemorySize::FpuState108);
        let guest = self.captured_fip_guest(fx_form);
        if let Some(g) = guest {
            let _ = self.engine.guest_store(area + off, &g.to_le_bytes()[..width], Some(Arc::as_ptr(&self.shared)));
        }
    }

    /// The guest PC of the x87 instruction the scratch captures point at. FXSAVE gives the full
    /// host FIP (Intel); otherwise (`!fx_only`) FNSTENV's low 32 bits are completed with the high
    /// bits of each cache region until block metadata resolves one.
    fn captured_fip_guest(&self, fx_only: bool) -> Option<u64> {
        let c = self.ctx();
        let x = &c.fx_scratch.0;
        let resolve = |a: u64| self.block_at_host(a).and_then(|b| b.meta_at(a)).map(|m| m.guest_pc).filter(|&g| g != 0);
        let fx = if self.mode == Mode::X64 {
            u64::from_le_bytes(x[8..16].try_into().unwrap())
        } else {
            u64::from(u32::from_le_bytes(x[8..12].try_into().unwrap()))
        };
        if let Some(g) = resolve(fx) {
            return Some(g);
        }
        // A FIP outside our caches is a guest address already (state moved in from another vCPU or
        // restored by the embedder): report it whole. The fixup's own FLDENV kept only its low half.
        let n = c.cache_count as usize;
        if fx != 0 && !c.cache_ranges[..n].iter().any(|&[lo, hi]| fx >= lo && fx < hi) {
            return Some(fx);
        }
        if fx_only {
            return None;
        }
        let low = u64::from(u32::from_le_bytes(x[512 + 12..512 + 16].try_into().unwrap()));
        c.cache_ranges[..c.cache_count as usize]
            .iter()
            .flat_map(|&[lo, hi]| [(lo & !0xFFFF_FFFF) | low, (hi & !0xFFFF_FFFF) | low])
            .find_map(resolve)
    }

    /// Emulate popf (always) and pushf (while single-stepping), keeping TF virtual.
    fn flags_insn(&mut self, ins: &Instruction) -> Result<(), Fault> {
        let w: u64 = match ins.code() {
            Code::Popfq | Code::Pushfq => 8,
            Code::Popfd | Code::Pushfd => 4,
            _ => return Err(Fault::GeneralProtection), // 16-bit forms
        };
        let mask = self.sp_mask();
        let sp = self.state().gpr[reg::RSP];
        if matches!(ins.mnemonic(), Mnemonic::Popf | Mnemonic::Popfd | Mnemonic::Popfq) {
            let v = self.load(sp & mask, w as usize)?;
            let fl = (self.state().rflags & !USER_FLAGS) | (v & USER_FLAGS) | 0x2;
            let s = self.state_mut();
            s.rflags = fl;
            s.gpr[reg::RSP] = (sp.wrapping_add(w) & mask) | (sp & !mask);
        } else {
            // RF and VM read as 0.
            let v = self.state().rflags & !0x3_0000;
            let at = sp.wrapping_sub(w) & mask;
            self.engine.guest_store(at, &v.to_le_bytes()[..w as usize], Some(Arc::as_ptr(&self.shared)))?;
            self.state_mut().gpr[reg::RSP] = at | (sp & !mask);
        }
        self.state_mut().rip = ins.next_ip();
        Ok(())
    }

    /// Emulate `mov sreg, r/m` / `pop sreg`. DS/ES/SS are flat: only the selector changes. FS/GS
    /// loads return `Exit::SegmentLoad` so the embedder can set the base.
    fn segment_load(&mut self, ins: &Instruction) -> Result<Option<Exit>, Fault> {
        let seg = ins.op0_register();
        let (value, pop_width) = if ins.mnemonic() == Mnemonic::Pop {
            let w: u64 = if self.mode == Mode::X64 { 8 } else { 4 };
            let sp = self.state().gpr[reg::RSP];
            (self.load(sp & self.sp_mask(), 2)? as u16, Some(w))
        } else {
            match ins.op1_kind() {
                OpKind::Register => (self.gpr_value(ins.op1_register()).ok_or(Fault::GeneralProtection)? as u16, None),
                OpKind::Memory => (self.load(self.effective_address(ins)?, 2)? as u16, None),
                _ => return Err(Fault::GeneralProtection),
            }
        };
        if let Some(w) = pop_width {
            let mask = self.sp_mask();
            let sp = self.state().gpr[reg::RSP];
            self.state_mut().gpr[reg::RSP] = (sp.wrapping_add(w) & mask) | (sp & !mask);
        }
        let (idx, s) = match seg {
            Register::ES => (0, Seg::Es),
            Register::SS => (2, Seg::Ss),
            Register::DS => (3, Seg::Ds),
            Register::FS => (4, Seg::Fs),
            Register::GS => (5, Seg::Gs),
            _ => return Err(Fault::InvalidOpcode),
        };
        self.state_mut().sel[idx] = value;
        let next = ins.next_ip();
        self.state_mut().rip = next;
        Ok(matches!(s, Seg::Fs | Seg::Gs).then_some(Exit::SegmentLoad { seg: s, selector: value, pc: ins.ip(), next }))
    }

    fn gpr_value(&self, r: Register) -> Option<u64> {
        let full = r.full_register();
        if !full.is_gpr64() {
            return None;
        }
        let v = self.state().gpr[full.number()];
        Some(match r.size() {
            8 => v,
            4 => v & 0xFFFF_FFFF,
            2 => v & 0xFFFF,
            _ => return None,
        })
    }

    /// Effective address of a memory operand: flat CS/DS/ES/SS (base 0), guest FS/GS bases.
    fn effective_address(&self, ins: &Instruction) -> Result<u64, Fault> {
        // The memory operand (`mov sreg, m16` has it second).
        let op = (0..ins.op_count()).find(|&i| ins.op_kind(i) == OpKind::Memory).unwrap_or(0);
        let ea = ins.virtual_address(op, 0, |reg, _, _| match reg {
            Register::ES | Register::CS | Register::SS | Register::DS => Some(0),
            Register::FS => Some(self.state().fs_base),
            Register::GS => Some(self.state().gs_base),
            r => self.gpr_value(r),
        });
        let ea = ea.ok_or(Fault::GeneralProtection)?;
        Ok(if self.mode == Mode::X86 { ea & 0xFFFF_FFFF } else { ea })
    }

    fn load(&self, addr: u64, size: usize) -> Result<u64, Fault> {
        let mut b = [0u8; 8];
        self.engine.guest_load(addr, &mut b[..size])?;
        Ok(u64::from_le_bytes(b))
    }

    fn sp_mask(&self) -> u64 {
        if self.mode == Mode::X86 {
            0xFFFF_FFFF
        } else {
            u64::MAX
        }
    }

    fn set_rip_for(&mut self, mode: Mode, ip: u64) {
        self.mode = mode;
        self.state_mut().rip = if mode == Mode::X86 { ip & 0xFFFF_FFFF } else { ip };
    }

    /// Emulate far jmp/call, retf and iret. On a fault, guest state is unchanged.
    fn far_transfer(&mut self, ins: &Instruction) -> Result<(), Fault> {
        let next = ins.next_ip();
        let mask = self.sp_mask();
        let sp = self.state().gpr[reg::RSP];
        match ins.mnemonic() {
            Mnemonic::Jmp | Mnemonic::Call => {
                // Target and the width of pushed values.
                let (sel, off, width) = match ins.op0_kind() {
                    OpKind::FarBranch32 => (ins.far_branch_selector(), u64::from(ins.far_branch32()), 4usize),
                    OpKind::Memory => {
                        let ea = self.effective_address(ins)?;
                        let osz = match ins.memory_size() {
                            MemorySize::SegPtr32 => 4,
                            MemorySize::SegPtr64 => 8,
                            _ => return Err(Fault::GeneralProtection),
                        };
                        let off = self.load(ea, osz)?;
                        let sel = self.load(ea + osz as u64, 2)? as u16;
                        (sel, off, osz)
                    }
                    _ => return Err(Fault::GeneralProtection),
                };
                let new_mode = self.mode_for(sel).ok_or(Fault::GeneralProtection)?;
                if ins.mnemonic() == Mnemonic::Call {
                    if self.mode == Mode::X64 && width != 8 {
                        // 64-bit far calls through m16:32: not needed so far.
                        return Err(Fault::GeneralProtection);
                    }
                    let w = width as u64;
                    let cs_at = sp.wrapping_sub(w) & mask;
                    let ip_at = sp.wrapping_sub(2 * w) & mask;
                    self.engine.guest_store(cs_at, &u64::from(self.cs()).to_le_bytes()[..width], Some(Arc::as_ptr(&self.shared)))?;
                    self.engine.guest_store(ip_at, &next.to_le_bytes()[..width], Some(Arc::as_ptr(&self.shared)))?;
                    self.state_mut().gpr[reg::RSP] = ip_at | (sp & !mask);
                }
                self.set_rip_for(new_mode, off);
            }
            Mnemonic::Retf => {
                let width: u64 = match ins.code() {
                    Code::Retfd | Code::Retfd_imm16 => 4,
                    Code::Retfq | Code::Retfq_imm16 => 8,
                    _ => return Err(Fault::GeneralProtection),
                };
                let ip = self.load(sp & mask, width as usize)?;
                let sel = self.load(sp.wrapping_add(width) & mask, 2)? as u16;
                let new_mode = self.mode_for(sel).ok_or(Fault::GeneralProtection)?;
                let imm = if ins.op_count() == 1 { u64::from(ins.immediate16()) } else { 0 };
                let new_sp = sp.wrapping_add(2 * width + imm) & mask;
                self.state_mut().gpr[reg::RSP] = new_sp | (sp & !mask);
                self.set_rip_for(new_mode, ip);
            }
            Mnemonic::Iretd | Mnemonic::Iretq => {
                let w: u64 = if ins.mnemonic() == Mnemonic::Iretq { 8 } else { 4 };
                let at = |i: u64| sp.wrapping_add(i * w) & mask;
                let ip = self.load(at(0), w as usize)?;
                let sel = self.load(at(1), 2)? as u16;
                let flags = self.load(at(2), w as usize)?;
                let new_mode = self.mode_for(sel).ok_or(Fault::GeneralProtection)?;
                // iretq always pops RSP/SS; a same-privilege iretd doesn't.
                let new_sp = if w == 8 { self.load(at(3), 8)? } else { at(3) | (sp & !mask) };
                let fl = (self.state().rflags & !USER_FLAGS) | (flags & USER_FLAGS) | 0x2;
                let s = self.state_mut();
                s.gpr[reg::RSP] = new_sp;
                s.rflags = fl;
                self.set_rip_for(new_mode, ip);
            }
            _ => return Err(Fault::GeneralProtection),
        }
        Ok(())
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
        let meta = self.block_at_host(host_pc).and_then(|b| b.meta_at(host_pc));
        let Some(meta) = meta.filter(|m| m.guest_pc != 0) else {
            panic!("umi: host fault {code:#x} at {host_pc:#x} outside any guest instruction");
        };
        for (slot, r) in [(SPILL_RAX, reg::RAX), (SPILL_RCX, reg::RCX), (SPILL_RDX, reg::RDX)] {
            if meta.restore & (1 << slot) != 0 {
                let v = self.ctx().spill[slot];
                self.state_mut().gpr[r] = v;
            }
        }
        // Budget: instructions from the faulting one on did not retire.
        if let Some(blk) = self.block_at_host(host_pc) {
            if blk.counted {
                let idx = blk.guest_pcs.iter().position(|&p| p == meta.guest_pc).unwrap_or(0);
                let n = blk.guest_pcs.len() - idx;
                self.refund(n);
            }
        }
        if meta.seg != translate::NO_SEG {
            let v = self.ctx().spill[SPILL_SEG];
            self.state_mut().gpr[meta.seg as usize] = v;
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
        // A store from a checked block may have changed source bytes and then faulted (e.g. a
        // partial REP): its post-store check never ran, so compare in place before returning.
        if let Some(b) = self.block_at_host(host_pc) {
            if !b.snapshot.is_empty() && !self.engine.source_matches(b.guest_pc, &b.snapshot) {
                let (lo, hi) = (b.guest_pc, b.source_end);
                self.stats.fault_recheck_invalidations += 1;
                self.invalidate_local(lo, hi);
            }
        }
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

/// Publishes the current thread as the vCPU's runner for the duration of `run`.
struct ThreadRegistration<'a>(&'a VcpuShared);

impl<'a> ThreadRegistration<'a> {
    fn new(shared: &'a VcpuShared) -> Self {
        *shared.thread.lock().unwrap() = crate::host::thread::Thread::current();
        ThreadRegistration(shared)
    }
}

impl Drop for ThreadRegistration<'_> {
    fn drop(&mut self) {
        drop(self.0.thread.lock().unwrap().take());
    }
}

/// Up to four contiguous (addr, len, mapping) pieces of an emulated access.
#[derive(Default)]
struct Pieces {
    items: [(u64, u64, Option<Mapping>); 4],
    len: usize,
}

impl Pieces {
    fn push(&mut self, (a, n, m): (u64, u64, Mapping)) -> Option<()> {
        let slot = self.items.get_mut(self.len)?;
        *slot = (a, n, Some(m));
        self.len += 1;
        Some(())
    }

    fn as_slice(&self) -> impl Iterator<Item = (u64, u64, Mapping)> + '_ {
        self.items[..self.len].iter().map(|&(a, n, m)| (a, n, m.unwrap()))
    }
}

#[inline]
fn edge_block_id(pc: u64) -> u32 {
    let mut x = pc.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    (x as u32) & ((EDGE_MAP_SIZE as u32) - 1)
}

#[inline]
fn afl_hit_bucket(count: u8) -> u64 {
    match count {
        0 | 1 => 0,
        2 => 1,
        3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        16..=31 => 5,
        32..=127 => 6,
        128..=255 => 7,
    }
}

#[cfg(test)]
mod coverage_tests {
    use super::*;
    use iced_x86::code_asm::*;

    #[test]
    fn coverage_slots_remain_stable_across_slab_growth_and_flush() {
        let engine = Engine::new().unwrap();
        let first = 0x1C00_0000;
        let second = first + PAGE;
        engine.map(first, 2 * PAGE, Prot::RX).unwrap();
        engine.write(first, &[0x0F, 0x05]).unwrap();
        engine.write(second, &[0x0F, 0x05]).unwrap();
        let mut cpu = Vcpu::new(&engine).unwrap();
        cpu.coverage_slab_size = 1;
        cpu.set_coverage_ranges(&[(first, second + 2)]);
        cpu.translate_block(first, Mode::X64, None).unwrap();
        let original = cpu.coverage_slots[&first];
        cpu.shrink_code_caches(0);
        cpu.translate_block(second, Mode::X64, None).unwrap();
        assert_eq!(cpu.stats.full_cache_flushes.iter().sum::<u64>(), 1);
        assert_ne!(original, cpu.coverage_slots[&second]);
        cpu.state_mut().rip = first;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        cpu.state_mut().rip = second;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        assert_eq!(cpu.take_coverage_hits(), vec![first, second]);
        cpu.flush();
        cpu.translate_block(first, Mode::X64, None).unwrap();
        assert_eq!(cpu.coverage_slots[&first], original);
        cpu.state_mut().rip = first;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        assert_eq!(cpu.take_coverage_hits(), vec![first]);
        assert_eq!(cpu.coverage_slot_count(), 2);
    }

    #[test]
    fn failed_block_translations_do_not_allocate_coverage_storage() {
        let base = 0x1C40_0000;
        let engine = Engine::new().unwrap();
        engine.map(base, PAGE, Prot::RX).unwrap();
        engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
        engine.write(base, &[0x06; 32]).unwrap();
        let mut cpu = Vcpu::new(&engine).unwrap();
        cpu.state_mut().gpr[reg::RSP] = base + 0x1_FF00;
        cpu.coverage_slab_size = 1;
        cpu.set_coverage_ranges(&[(base, base + 2 * PAGE)]);
        for offset in 0..32 {
            let pc = base + offset;
            cpu.state_mut().rip = pc;
            assert_eq!(
                cpu.run(),
                Exit::Fault {
                    pc,
                    fault: Fault::InvalidOpcode
                }
            );
            let pc = pc + PAGE;
            cpu.state_mut().rip = pc;
            assert_eq!(
                cpu.run(),
                Exit::Fault {
                    pc,
                    fault: Fault::Access {
                        addr: pc,
                        access: Access::Execute
                    }
                }
            );
        }
        let hook = cpu.add_exec_hook(base, base + 1);
        cpu.state_mut().rip = base;
        assert_eq!(cpu.run(), Exit::Hook { pc: base });
        cpu.remove_exec_hook(hook);
        assert_eq!(cpu.coverage_slot_count(), 0);
        assert!(cpu.coverage_slots.is_empty());
        assert!(cpu.coverage_slabs.is_empty());
        engine.write(base, &[0x0F, 0x05]).unwrap();
        cpu.state_mut().rip = base;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        assert_eq!(cpu.take_coverage_hits(), vec![base]);
        assert_eq!(cpu.coverage_slot_count(), 1);
        assert_eq!(cpu.coverage_slabs.len(), 1);
    }

    #[test]
    fn failed_translation_at_a_slab_boundary_preserves_existing_hits() {
        let base = 0x1C50_0000;
        let second = base + PAGE;
        let engine = Engine::new().unwrap();
        engine.map(base, 2 * PAGE, Prot::RX).unwrap();
        engine.map(base + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
        engine.write(base, &[0x0F, 0x05]).unwrap();
        engine.write(second, &[0x06]).unwrap();
        let mut cpu = Vcpu::new(&engine).unwrap();
        cpu.state_mut().gpr[reg::RSP] = base + 0x1_FF00;
        cpu.coverage_slab_size = 1;
        cpu.set_coverage_ranges(&[(base, second + PAGE)]);
        cpu.state_mut().rip = base;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        let original = cpu.coverage_slots[&base];
        cpu.state_mut().rip = second;
        assert_eq!(
            cpu.run(),
            Exit::Fault {
                pc: second,
                fault: Fault::InvalidOpcode
            }
        );
        assert_eq!(cpu.coverage_slot_count(), 1);
        assert_eq!(cpu.coverage_slabs.len(), 1);
        let mut hits = [u64::MAX; 2];
        assert_eq!(cpu.take_coverage_hits_into(&mut hits), 1);
        assert_eq!(hits, [base, u64::MAX]);
        engine.write(second, &[0x0F, 0x05]).unwrap();
        cpu.state_mut().rip = second;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        assert_eq!(cpu.take_coverage_hits(), vec![second]);
        assert_eq!(cpu.coverage_slots[&base], original);
        assert_eq!(cpu.coverage_slot_count(), 2);
        assert_eq!(cpu.coverage_slabs.len(), 2);
    }

    #[test]
    fn a_block_larger_than_the_cache_does_not_allocate_coverage_storage() {
        let base = 0x1C60_0000;
        let engine = Engine::new().unwrap();
        engine.map(base, PAGE, Prot::RX).unwrap();
        engine.write(base, &[0x0F, 0x05]).unwrap();
        let mut cpu = Vcpu::new(&engine).unwrap();
        cpu.coverage_slab_size = 1;
        cpu.set_coverage_ranges(&[(base, base + PAGE)]);
        cpu.cache_for(base, Mode::X64);
        cpu.shrink_code_caches(0);
        assert!(
            matches!(cpu.translate_block(base, Mode::X64, None), Err(Exit::Unsupported { pc, .. }) if pc == base)
        );
        assert_eq!(cpu.coverage_slot_count(), 0);
        assert!(cpu.coverage_slots.is_empty());
        assert!(cpu.coverage_slabs.is_empty());
    }

    #[test]
    fn block_coverage_store_records_and_rearms_in_both_guest_modes() {
        for (mode, base, instruction) in [
            (Mode::X64, 0x1C70_0000, [0x0F, 0x05]),
            (Mode::X86, 0x1C71_0000, [0x0F, 0x34]),
        ] {
            let engine = Engine::new().unwrap();
            engine.map(base, PAGE, Prot::RX).unwrap();
            engine.write(base, &instruction).unwrap();
            let mut cpu = Vcpu::new(&engine).unwrap();
            cpu.set_mode(mode);
            cpu.set_coverage_ranges(&[(base, base + PAGE)]);
            for _ in 0..2 {
                cpu.state_mut().rip = base;
                assert!(matches!(cpu.run(), Exit::Syscall { .. }));
                assert_eq!(cpu.take_coverage_hits(), vec![base]);
                assert!(cpu.take_coverage_hits().is_empty());
            }
        }
    }

    #[test]
    fn edge_coverage_distinguishes_paths_buckets_and_preserves_flags() {
        let engine = Engine::new().unwrap();
        let base = 0x1C20_0000u64;
        engine.map(base, 0x1_0000, Prot::RX).unwrap();

        // Loop `rcx` times across two blocks while checking RFLAGS (OF + ZF + CF) across block entry.
        let mut a = CodeAssembler::new(64).unwrap();
        let mut loop_head = a.create_label();
        let mut done = a.create_label();
        let mut branch_b = a.create_label();
        a.test(rax, rax).unwrap();
        a.jnz(branch_b).unwrap();
        a.mov(rdx, 1u64).unwrap();
        a.jmp(loop_head).unwrap();
        a.set_label(&mut branch_b).unwrap();
        a.mov(rdx, 2u64).unwrap();
        a.set_label(&mut loop_head).unwrap();
        a.test(rcx, rcx).unwrap();
        a.jz(done).unwrap();
        a.dec(rcx).unwrap();
        // Set OF=1 and CF=1 before jumping into loop_head to prove edge prologue preserves RFLAGS.
        a.mov(r8d, 0x7FFF_FFFF).unwrap();
        a.add(r8d, 1).unwrap(); // OF=1, SF=1
        a.stc().unwrap(); // CF=1
        a.jmp(loop_head).unwrap();
        a.set_label(&mut done).unwrap();
        a.seto(r9b).unwrap();
        a.setc(r10b).unwrap();
        a.syscall().unwrap();
        let code = a.assemble(base).unwrap();
        engine.write(base, &code).unwrap();

        let mut cpu = Vcpu::new(&engine).unwrap();
        cpu.set_coverage_mode(CoverageMode::Edge);
        cpu.set_coverage_ranges(&[(base, base + code.len() as u64)]);

        // Path A, 1 loop iteration.
        cpu.state_mut().rip = base;
        cpu.state_mut().gpr[reg::RAX] = 0;
        cpu.state_mut().gpr[reg::RCX] = 1;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        // Verify OF and CF survived the edge-coverage prologue into `loop_head` -> `done`? Note `test rcx, rcx` clears OF/CF,
        // so test flag preservation explicitly with a dedicated jump below.
        let hits_a_1 = cpu.take_coverage_hits();
        assert!(!hits_a_1.is_empty());
        assert!(hits_a_1.iter().all(|&f| f < (1 << 20)));

        // Path B, 1 loop iteration -> must differ from Path A.
        cpu.state_mut().rip = base;
        cpu.state_mut().gpr[reg::RAX] = 1;
        cpu.state_mut().gpr[reg::RCX] = 1;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        let hits_b_1 = cpu.take_coverage_hits();
        assert_ne!(hits_a_1, hits_b_1);

        // Path A, 10 loop iterations -> must land in a different AFL hit-count bucket than 1 iteration.
        cpu.state_mut().rip = base;
        cpu.state_mut().gpr[reg::RAX] = 0;
        cpu.state_mut().gpr[reg::RCX] = 10;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        let hits_a_10 = cpu.take_coverage_hits();
        assert_ne!(hits_a_1, hits_a_10);

        // Path A, 300 loop iterations -> saturation at 255 (must NOT wrap 256 -> 0 and lose the edge!).
        cpu.state_mut().rip = base;
        cpu.state_mut().gpr[reg::RAX] = 0;
        cpu.state_mut().gpr[reg::RCX] = 300;
        assert!(matches!(cpu.run(), Exit::Syscall { .. }));
        let hits_a_300 = cpu.take_coverage_hits();
        assert!(hits_a_300.iter().any(|&f| (f & 7) == 7), "saturated loop edge must hit bucket 7");
    }

    #[test]
    fn edge_coverage_preserves_rflags_x64_and_x86() {
        for (bits, base) in [(64u32, 0x1C30_0000u64), (32u32, 0x1C31_0000u64)] {
            let engine = Engine::new().unwrap();
            engine.map(base, 0x1_0000, Prot::RX).unwrap();
            let mut a = CodeAssembler::new(bits).unwrap();
            let mut target = a.create_label();
            // Set OF=1, SF=1, CF=1, ZF=0, then jump to a separate covered basic block and read flags.
            a.mov(eax, 0x7FFF_FFFFu32).unwrap();
            a.add(eax, 1).unwrap(); // OF=1, SF=1, ZF=0, AF=1, PF=1
            a.stc().unwrap(); // CF=1
            a.jmp(target).unwrap();
            a.nop().unwrap();
            a.set_label(&mut target).unwrap();
            a.seto(bl).unwrap();
            a.setc(bh).unwrap();
            a.sets(dl).unwrap();
            a.setz(dh).unwrap();
            if bits == 64 {
                a.syscall().unwrap();
            } else {
                a.sysenter().unwrap();
            }
            let code = a.assemble(base).unwrap();
            engine.write(base, &code).unwrap();

            let mut cpu = Vcpu::new(&engine).unwrap();
            if bits == 32 {
                cpu.set_mode(Mode::X86);
            }
            cpu.set_coverage_mode(CoverageMode::Edge);
            cpu.set_coverage_ranges(&[(base, base + code.len() as u64)]);
            cpu.state_mut().rip = base;
            cpu.state_mut().gpr[reg::RBX] = 0;
            cpu.state_mut().gpr[reg::RDX] = 0;
            assert!(matches!(cpu.run(), Exit::Syscall { .. }));
            let rbx_val = cpu.state().gpr[reg::RBX];
            let rdx_val = cpu.state().gpr[reg::RDX];
            assert_eq!(rbx_val & 0xFF, 1, "OF must be preserved in {bits}-bit mode");
            assert_eq!((rbx_val >> 8) & 0xFF, 1, "CF must be preserved in {bits}-bit mode");
            assert_eq!(rdx_val & 0xFF, 1, "SF must be preserved in {bits}-bit mode");
            assert_eq!((rdx_val >> 8) & 0xFF, 0, "ZF must be preserved in {bits}-bit mode");
            let hits = cpu.take_coverage_hits();
            assert_eq!(hits.len(), 2, "entry and jump target blocks must each record an edge in {bits}-bit mode");
        }
    }
}
