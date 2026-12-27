//! Page-granular guest memory on top of 64 KiB-granular host reservations (Windows).
//!
//! Windows reserves address space in 64 KiB granules, but guests map, protect and free pages. The
//! space reserves every granule a guest mapping touches (failing if the host owns any of them), and
//! commits exactly the guest's pages inside. Reservations count their committed pages and are
//! released when the last one goes. Operations are split at reservation boundaries, which
//! VirtualAlloc/VirtualProtect/VirtualFree can't span.

use super::memory::{host_prot, MemError};
use crate::state::Prot;
use std::collections::BTreeMap;
use windows_sys::Win32::System::Memory::*;

const PAGE: u64 = 0x1000;
const GRANULE: u64 = 0x1_0000;
const MEM_WRITE_WATCH: u32 = 0x0020_0000;

struct Reservation {
    size: u64,
    /// Committed guest pages inside.
    pages: u64,
}

#[derive(Default)]
pub struct Space {
    res: BTreeMap<u64, Reservation>,
    /// Guest address-space reservations (start -> end, granule aligned): their host reservations
    /// stay even with no page committed, so the host can't take the range.
    pins: BTreeMap<u64, u64>,
    /// Address space `disown` handed to the embedder (start -> end), taken back by `reclaim`.
    handed: BTreeMap<u64, u64>,
}

fn last_error() -> u32 {
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

impl Space {
    /// `[addr, addr+size)` split at reservation boundaries (all of it must be reserved).
    fn chunks(&self, addr: u64, size: u64) -> Vec<(u64, u64)> {
        let end = addr + size;
        let mut out = Vec::new();
        let mut p = addr;
        while p < end {
            let (&base, r) = self.res.range(..=p).next_back().expect("range outside our reservations");
            let r_end = base + r.size;
            assert!(p < r_end, "range outside our reservations");
            let e = end.min(r_end);
            out.push((p, e - p));
            p = e;
        }
        out
    }

    /// Reserve whatever granules of `[lo, hi)` aren't reserved yet. On failure, releases what this
    /// call reserved and reports the conflict.
    fn reserve(&mut self, lo: u64, hi: u64) -> Result<(), MemError> {
        let mut new = Vec::new();
        let mut p = lo;
        while p < hi {
            if let Some((&base, r)) = self.res.range(..=p).next_back() {
                if p < base + r.size {
                    p = base + r.size;
                    continue;
                }
            }
            let gap_end = self.res.range(p..).next().map_or(hi, |(&b, _)| b.min(hi));
            let got = unsafe { VirtualAlloc(p as *const _, (gap_end - p) as usize, MEM_RESERVE | MEM_WRITE_WATCH, PAGE_NOACCESS) };
            if got as u64 != p {
                let err = last_error();
                if !got.is_null() {
                    unsafe { VirtualFree(got, 0, MEM_RELEASE) };
                }
                for (b, _) in new {
                    unsafe { VirtualFree(b as *mut _, 0, MEM_RELEASE) };
                    self.res.remove(&b);
                }
                return Err(MemError("address range is in use by the host", err));
            }
            self.res.insert(p, Reservation { size: gap_end - p, pages: 0 });
            new.push((p, gap_end - p));
            p = gap_end;
        }
        super::release_handed(&mut self.handed, lo, hi);
        Ok(())
    }

    fn pinned(&self, base: u64, size: u64) -> bool {
        self.pins.range(..base + size).next_back().is_some_and(|(_, &e)| e > base)
    }

    /// The host reservations this space holds that overlap `[lo, hi)`, in address order.
    pub fn owned_in(&self, lo: u64, hi: u64, mut f: impl FnMut(u64, u64)) {
        let first = self.res.range(..=lo).next_back().map_or(lo, |(&b, _)| b);
        for (&b, r) in self.res.range(first..hi) {
            if b + r.size > lo {
                f(b, b + r.size);
            }
        }
    }

    /// Whether `addr` lies in host address space this space reserved.
    pub fn owns(&self, addr: u64) -> bool {
        self.res.range(..=addr).next_back().is_some_and(|(&b, r)| addr < b + r.size)
    }

    /// Reserve `[addr, addr+size)` (rounded out to granules) for later guest mappings.
    pub fn reserve_range(&mut self, addr: u64, size: u64) -> Result<(), MemError> {
        let lo = addr & !(GRANULE - 1);
        let hi = (addr + size + GRANULE - 1) & !(GRANULE - 1);
        self.reserve(lo, hi)?;
        // Merge with overlapping or adjacent pins.
        let (mut lo2, mut hi2) = (lo, hi);
        let touching: Vec<u64> = self.pins.range(..=hi).filter(|(_, &e)| e >= lo).map(|(&b, _)| b).collect();
        for b in touching {
            let e = self.pins.remove(&b).unwrap();
            lo2 = lo2.min(b);
            hi2 = hi2.max(e);
        }
        self.pins.insert(lo2, hi2);
        Ok(())
    }

    /// Drop guest reservations inside `[addr, addr+size)` and release host reservations that are
    /// left without pages or pins. Windows releases only whole host reservations, so one that is
    /// still partly in use stays (and keeps its address space from the host) until all of it is
    /// free.
    pub fn release_range(&mut self, addr: u64, size: u64) {
        let (lo, hi) = (addr & !(GRANULE - 1), (addr + size + GRANULE - 1) & !(GRANULE - 1));
        let pins: Vec<(u64, u64)> = self.pins.range(..hi).filter(|(_, &e)| e > lo).map(|(&b, &e)| (b, e)).collect();
        for (b, e) in pins {
            self.pins.remove(&b);
            // Keep the parts of a pin outside the released range.
            if b < lo {
                self.pins.insert(b, lo);
            }
            if e > hi {
                self.pins.insert(hi, e);
            }
        }
        let empty: Vec<u64> = self
            .res
            .range(..hi)
            .filter(|(&b, r)| b + r.size > lo && r.pages == 0)
            .map(|(&b, _)| b)
            .collect();
        for b in empty {
            let size = self.res[&b].size;
            if !self.pinned(b, size) {
                unsafe { VirtualFree(b as *mut _, 0, MEM_RELEASE) };
                self.res.remove(&b);
            }
        }
    }

    /// Commit zeroed pages `[addr, addr+size)` (page aligned; the caller guarantees no guest
    /// mapping overlaps).
    pub fn map(&mut self, addr: u64, size: u64, prot: Prot) -> Result<(), MemError> {
        let lo = addr & !(GRANULE - 1);
        let hi = (addr + size + GRANULE - 1) & !(GRANULE - 1);
        self.reserve(lo, hi)?;
        for (a, n) in self.chunks(addr, size) {
            let p = unsafe { VirtualAlloc(a as *const _, n as usize, MEM_COMMIT, host_prot(prot)) };
            if p.is_null() {
                let err = last_error();
                self.unmap(addr, a - addr);
                return Err(MemError("VirtualAlloc(MEM_COMMIT) failed", err));
            }
            let base = self.res.range(..=a).next_back().map(|(&b, _)| b).unwrap();
            self.res.get_mut(&base).unwrap().pages += n / PAGE;
        }
        Ok(())
    }

    /// Decommit `[addr, addr+size)`; release reservations that become empty.
    pub fn unmap(&mut self, addr: u64, size: u64) {
        for (a, n) in self.chunks(addr, size) {
            unsafe { VirtualFree(a as *mut _, n as usize, MEM_DECOMMIT) };
            let base = self.res.range(..=a).next_back().map(|(&b, _)| b).unwrap();
            let r = self.res.get_mut(&base).unwrap();
            r.pages -= n / PAGE;
            let (pages, size) = (r.pages, r.size);
            if pages == 0 && !self.pinned(base, size) {
                unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
                self.res.remove(&base);
            }
        }
    }

    /// Give up reservations inside `[addr, addr+size)` (rounded out to granules) without releasing
    /// them: something else, such as a driver mapping placed there, owns that address space now.
    /// Fails, changing nothing, if a reservation there holds guest pages or reaches outside it.
    pub fn disown(&mut self, addr: u64, size: u64) -> bool {
        if !self.can_disown(addr, size) {
            return false;
        }
        let (lo, hi) = (addr & !(GRANULE - 1), (addr + size + GRANULE - 1) & !(GRANULE - 1));
        let mut bases = Vec::new();
        self.owned_in(addr, addr + size, |b, _| bases.push(b));
        for b in bases {
            let r = self.res.remove(&b).unwrap();
            self.handed.insert(b, b + r.size);
        }
        let pins: Vec<(u64, u64)> = self.pins.range(..hi).filter(|(_, &e)| e > lo).map(|(&b, &e)| (b, e)).collect();
        for (b, e) in pins {
            self.pins.remove(&b);
            if b < lo {
                self.pins.insert(b, lo);
            }
            if e > hi {
                self.pins.insert(hi, e);
            }
        }
        true
    }

    /// Whether `disown` would succeed: every reservation there lies inside the range and holds no
    /// guest pages.
    pub fn can_disown(&self, addr: u64, size: u64) -> bool {
        let (lo, hi) = (addr & !(GRANULE - 1), (addr + size + GRANULE - 1) & !(GRANULE - 1));
        let mut valid = true;
        self.owned_in(addr, addr + size, |b, e| valid &= b >= lo && e <= hi && self.res[&b].pages == 0);
        valid
    }

    /// Change the protection of `[addr, addr+size)`, including memory outside the reservations that
    /// the embedder mapped into the guest as it is (`Engine::map_external`).
    pub fn protect(&self, addr: u64, size: u64, prot: Prot, _before: Option<&[(u64, u64, Prot)]>) -> Result<(), MemError> {
        // VirtualProtect can't span allocations, and the range can cover several: the engine's
        // reservations, and memory outside them that may be several adjacent allocations.
        let end = addr + size;
        let mut regions = Vec::new();
        let mut allocations: Vec<(u64, u64, u64)> = Vec::new();
        let mut p = addr;
        while p < end {
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
            if unsafe { VirtualQuery(p as *const _, &mut info, core::mem::size_of_val(&info)) } == 0 {
                return Err(MemError("VirtualQuery failed", last_error()));
            }
            let region_end = (info.BaseAddress as u64 + info.RegionSize as u64).min(end);
            let allocation = info.AllocationBase as u64;
            regions.push((p, region_end - p, info.Protect));
            match allocations.last_mut() {
                Some((base, _, e)) if *base == allocation && *e == p => *e = region_end,
                _ => allocations.push((allocation, p, region_end)),
            }
            p = region_end;
        }
        for &(_, a, e) in &allocations {
            if let Err(error) = super::memory::protect(a, (e - a) as usize, prot) {
                for &(r, n, old) in regions.iter().take_while(|&&(r, _, _)| r < a) {
                    let mut previous = 0;
                    unsafe { VirtualProtect(r as *const _, n as usize, old, &mut previous) };
                }
                return Err(error);
            }
        }
        Ok(())
    }

    /// Release what is left of the handed-over address space in `[addr, addr+size)`: the
    /// embedder says its mapping there is gone. Every allocation lying wholly in it with nothing
    /// committed (what a driver keeps after unmapping a placed mapping) is released; anything else
    /// stays. The rest of a handed range stays handed over.
    pub fn reclaim(&mut self, addr: u64, size: u64) -> Result<(), MemError> {
        let end = addr + size;
        let mut handed: Vec<(u64, u64)> = Vec::new();
        for (&b, &e) in self.handed.range(..end).filter(|(_, &e)| e > addr) {
            let (b, e) = (b.max(addr), e.min(end));
            match handed.last_mut() {
                Some(last) if last.1 == b => last.1 = e,
                _ => handed.push((b, e)),
            }
        }
        for (lo, hi) in handed {
            let mut p = lo;
            while p < hi {
                let info = query(p).ok_or(MemError("VirtualQuery failed", last_error()))?;
                let base = info.AllocationBase as u64;
                if info.State == MEM_RESERVE && base >= lo {
                    if let Some(alloc_end) = reserved_allocation_end(base).filter(|&e| e <= hi) {
                        unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
                        p = alloc_end;
                        continue;
                    }
                }
                p = info.BaseAddress as u64 + info.RegionSize as u64;
            }
        }
        super::release_handed(&mut self.handed, addr, end);
        Ok(())
    }
}

fn query(at: u64) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
    (unsafe { VirtualQuery(at as *const _, &mut info, core::mem::size_of_val(&info)) } != 0).then_some(info)
}

fn reserved_allocation_end(base: u64) -> Option<u64> {
    let mut p = base;
    while let Some(info) = query(p).filter(|i| i.AllocationBase as u64 == base) {
        if info.State != MEM_RESERVE {
            return None;
        }
        p = info.BaseAddress as u64 + info.RegionSize as u64;
    }
    Some(p)
}

impl Drop for Space {
    fn drop(&mut self) {
        for &base in self.res.keys() {
            unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        }
    }
}
