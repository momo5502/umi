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
            if r.pages == 0 {
                unsafe { VirtualFree(base as *mut _, 0, MEM_RELEASE) };
                self.res.remove(&base);
            }
        }
    }

    pub fn protect(&self, addr: u64, size: u64, prot: Prot) -> Result<(), MemError> {
        for (a, n) in self.chunks(addr, size) {
            super::memory::protect(a, n as usize, prot)?;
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
