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
}

fn last_error() -> u32 {
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

impl Space {
    /// `[addr, addr+size)` split into the parts inside this space's reservations (true) and outside
    /// them (false: memory the embedder owns, mapped into the guest as it is).
    fn segments(&self, addr: u64, size: u64) -> Vec<(u64, u64, bool)> {
        let end = addr + size;
        let mut out = Vec::new();
        let mut p = addr;
        while p < end {
            let inside = self.res.range(..=p).next_back().filter(|(&b, r)| p < b + r.size).map(|(&b, r)| b + r.size);
            let e = match inside {
                Some(r_end) => end.min(r_end),
                None => self.res.range(p..).next().map_or(end, |(&b, _)| b.min(end)),
            };
            out.push((p, e - p, inside.is_some()));
            p = e;
        }
        out
    }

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
            let got = unsafe { VirtualAlloc(p as *const _, (gap_end - p) as usize, MEM_RESERVE, PAGE_NOACCESS) };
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
            self.res.remove(&b);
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
    pub fn protect(&self, addr: u64, size: u64, prot: Prot) -> Result<(), MemError> {
        for (a, n, ours) in self.segments(addr, size) {
            if ours {
                super::memory::protect(a, n as usize, prot)?;
                continue;
            }
            // VirtualProtect can't span allocations, and memory outside the reservations can be
            // several adjacent ones.
            let end = a + n;
            let mut p = a;
            while p < end {
                // SAFETY: a query of this process's address space.
                let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
                if unsafe { VirtualQuery(p as *const _, &mut info, core::mem::size_of_val(&info)) } == 0 {
                    return Err(MemError("VirtualQuery failed", last_error()));
                }
                let region_end = (info.BaseAddress as u64 + info.RegionSize as u64).min(end);
                super::memory::protect(p, (region_end - p) as usize, prot)?;
                p = region_end;
            }
        }
        Ok(())
    }
}

impl Drop for Space {
    fn drop(&mut self) {
        for &base in self.res.keys() {
            unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
        }
    }
}
