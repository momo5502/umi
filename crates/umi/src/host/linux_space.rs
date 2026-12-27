//! Page-granular guest address space backed by Linux anonymous mappings.

use super::memory::{host_prot, MemError};
use crate::state::Prot;
use core::ffi::c_void;
use std::collections::BTreeMap;

const PAGE: u64 = 0x1000;
const GRANULE: u64 = PAGE;

struct Reservation {
    size: u64,
    pages: u64,
}

#[derive(Default)]
pub struct Space {
    res: BTreeMap<u64, Reservation>,
    pins: BTreeMap<u64, u64>,
    /// Address space `disown` handed to the embedder (start -> end), taken back by `reclaim`.
    handed: BTreeMap<u64, u64>,
    fail_next_query: core::sync::atomic::AtomicBool,
}

fn errno() -> u32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0) as u32
}

fn release(base: u64, size: u64) {
    unsafe { libc::munmap(base as *mut c_void, size as usize) };
}

/// The host mappings overlapping `[lo, hi)`, clipped to it: (start, end, protection, private anonymous).
fn host_areas(lo: u64, hi: u64) -> Option<Vec<(u64, u64, i32, bool)>> {
    let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
    let mut out = Vec::new();
    for line in maps.lines() {
        let mut fields = line.split_ascii_whitespace();
        let (Some(range), Some(perms)) = (fields.next(), fields.next()) else { continue };
        let Some((start, stop)) = range.split_once('-') else { continue };
        let (Ok(start), Ok(stop)) = (u64::from_str_radix(start, 16), u64::from_str_radix(stop, 16)) else { continue };
        if stop <= lo || start >= hi {
            continue;
        }
        let p = perms.as_bytes();
        let prot = (if p[0] == b'r' { libc::PROT_READ } else { 0 })
            | (if p[1] == b'w' { libc::PROT_WRITE } else { 0 })
            | (if p[2] == b'x' { libc::PROT_EXEC } else { 0 });
        let private_anonymous = p[3] == b'p' && fields.nth(3).is_none();
        out.push((start.max(lo), stop.min(hi), prot, private_anonymous));
    }
    Some(out)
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

    fn chunks(&self, addr: u64, size: u64) -> Vec<(u64, u64)> {
        let end = addr + size;
        let mut out = Vec::new();
        let mut p = addr;
        while p < end {
            let (&base, reservation) = self
                .res
                .range(..=p)
                .next_back()
                .expect("range outside our reservations");
            let reservation_end = base + reservation.size;
            assert!(p < reservation_end, "range outside our reservations");
            let chunk_end = end.min(reservation_end);
            out.push((p, chunk_end - p));
            p = chunk_end;
        }
        out
    }

    fn reserve(&mut self, lo: u64, hi: u64) -> Result<(), MemError> {
        let mut new = Vec::new();
        let mut p = lo;
        while p < hi {
            if let Some((&base, reservation)) = self.res.range(..=p).next_back() {
                if p < base + reservation.size {
                    p = base + reservation.size;
                    continue;
                }
            }
            let gap_end = self
                .res
                .range(p..)
                .next()
                .map_or(hi, |(&base, _)| base.min(hi));
            let size = gap_end - p;
            let got = unsafe {
                libc::mmap(
                    p as *mut c_void,
                    size as usize,
                    libc::PROT_NONE,
                    libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
                    -1,
                    0,
                )
            };
            if got == libc::MAP_FAILED || got as u64 != p {
                let error = errno();
                if got != libc::MAP_FAILED {
                    release(got as u64, size);
                }
                for base in new {
                    let reservation = self.res.remove(&base).unwrap();
                    release(base, reservation.size);
                }
                return Err(MemError("address range is in use by the host", error));
            }
            self.res.insert(p, Reservation { size, pages: 0 });
            new.push(p);
            p = gap_end;
        }
        super::release_handed(&mut self.handed, lo, hi);
        Ok(())
    }

    fn pinned(&self, base: u64, size: u64) -> bool {
        self.pins
            .range(..base + size)
            .next_back()
            .is_some_and(|(_, &end)| end > base)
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

    pub fn owns(&self, addr: u64) -> bool {
        self.res
            .range(..=addr)
            .next_back()
            .is_some_and(|(&base, reservation)| addr < base + reservation.size)
    }

    pub fn reserve_range(&mut self, addr: u64, size: u64) -> Result<(), MemError> {
        let lo = addr & !(GRANULE - 1);
        let hi = (addr + size + GRANULE - 1) & !(GRANULE - 1);
        self.reserve(lo, hi)?;
        let (mut merged_lo, mut merged_hi) = (lo, hi);
        let touching: Vec<u64> = self
            .pins
            .range(..=hi)
            .filter(|(_, &end)| end >= lo)
            .map(|(&base, _)| base)
            .collect();
        for base in touching {
            let end = self.pins.remove(&base).unwrap();
            merged_lo = merged_lo.min(base);
            merged_hi = merged_hi.max(end);
        }
        self.pins.insert(merged_lo, merged_hi);
        Ok(())
    }

    pub fn release_range(&mut self, addr: u64, size: u64) {
        let (lo, hi) = (
            addr & !(GRANULE - 1),
            (addr + size + GRANULE - 1) & !(GRANULE - 1),
        );
        let pins: Vec<(u64, u64)> = self
            .pins
            .range(..hi)
            .filter(|(_, &end)| end > lo)
            .map(|(&base, &end)| (base, end))
            .collect();
        for (base, end) in pins {
            self.pins.remove(&base);
            if base < lo {
                self.pins.insert(base, lo);
            }
            if end > hi {
                self.pins.insert(hi, end);
            }
        }
        let empty: Vec<u64> = self
            .res
            .range(..hi)
            .filter(|(&base, reservation)| base + reservation.size > lo && reservation.pages == 0)
            .map(|(&base, _)| base)
            .collect();
        for base in empty {
            let size = self.res[&base].size;
            if !self.pinned(base, size) {
                release(base, size);
                self.res.remove(&base);
            }
        }
    }

    pub fn map(&mut self, addr: u64, size: u64, prot: Prot) -> Result<(), MemError> {
        let lo = addr & !(GRANULE - 1);
        let hi = (addr + size + GRANULE - 1) & !(GRANULE - 1);
        self.reserve(lo, hi)?;
        for (chunk_addr, chunk_size) in self.chunks(addr, size) {
            if unsafe {
                libc::mprotect(
                    chunk_addr as *mut c_void,
                    chunk_size as usize,
                    host_prot(prot),
                )
            } != 0
            {
                let error = errno();
                self.unmap(addr, chunk_addr - addr);
                return Err(MemError(
                    "mprotect failed while mapping guest memory",
                    error,
                ));
            }
            let base = self
                .res
                .range(..=chunk_addr)
                .next_back()
                .map(|(&base, _)| base)
                .unwrap();
            self.res.get_mut(&base).unwrap().pages += chunk_size / PAGE;
        }
        Ok(())
    }

    pub fn unmap(&mut self, addr: u64, size: u64) {
        for (chunk_addr, chunk_size) in self.chunks(addr, size) {
            unsafe {
                libc::mprotect(
                    chunk_addr as *mut c_void,
                    chunk_size as usize,
                    libc::PROT_NONE,
                );
                libc::madvise(
                    chunk_addr as *mut c_void,
                    chunk_size as usize,
                    libc::MADV_DONTNEED,
                );
            }
            let base = self
                .res
                .range(..=chunk_addr)
                .next_back()
                .map(|(&base, _)| base)
                .unwrap();
            let reservation = self.res.get_mut(&base).unwrap();
            reservation.pages -= chunk_size / PAGE;
            let (pages, reservation_size) = (reservation.pages, reservation.size);
            if pages == 0 && !self.pinned(base, reservation_size) {
                release(base, reservation_size);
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

    /// Page-granular Linux disown: splits any reservation extending outside `[addr, addr+size)` so
    /// external mappings can take over an unmapped sub-range inside a larger host reservation.
    pub fn disown_split(&mut self, addr: u64, size: u64, mut mapped_pages: impl FnMut(u64, u64) -> u64) {
        let (lo, hi) = (addr & !(GRANULE - 1), (addr + size + GRANULE - 1) & !(GRANULE - 1));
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
        let mut overlapping = Vec::new();
        self.owned_in(lo, hi, |b, e| overlapping.push((b, e)));
        for (b, e) in overlapping {
            self.res.remove(&b).unwrap();
            let cut_lo = b.max(lo);
            let cut_hi = e.min(hi);
            self.handed.insert(cut_lo, cut_hi);
            if b < lo {
                let pages = mapped_pages(b, lo);
                if pages == 0 && !self.pinned(b, lo - b) {
                    release(b, lo - b);
                } else {
                    self.res.insert(b, Reservation { size: lo - b, pages });
                }
            }
            if e > hi {
                let pages = mapped_pages(hi, e);
                if pages == 0 && !self.pinned(hi, e - hi) {
                    release(hi, e - hi);
                } else {
                    self.res.insert(hi, Reservation { size: e - hi, pages });
                }
            }
        }
    }

    fn host_areas(&self, lo: u64, hi: u64) -> Option<Vec<(u64, u64, i32, bool)>> {
        if self.fail_next_query.swap(false, core::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        host_areas(lo, hi)
    }

    pub(crate) fn fail_next_host_query(&mut self) {
        self.fail_next_query.store(true, core::sync::atomic::Ordering::Relaxed);
    }

    /// Whether `disown` would succeed: every reservation there lies inside the range and holds no
    /// guest pages.
    pub fn can_disown(&self, addr: u64, size: u64) -> bool {
        let (lo, hi) = (addr & !(GRANULE - 1), (addr + size + GRANULE - 1) & !(GRANULE - 1));
        let mut valid = true;
        self.owned_in(addr, addr + size, |b, e| valid &= b >= lo && e <= hi && self.res[&b].pages == 0);
        valid
    }

    /// Release what is left of the handed-over address space in `[addr, addr+size)`: the
    /// embedder says its mapping there is gone. The inaccessible private anonymous areas in it
    /// (what a driver keeps after unmapping a placed mapping) are unmapped; anything else stays.
    /// The rest of a handed range stays handed over.
    pub fn reclaim(&mut self, addr: u64, size: u64) -> Result<(), MemError> {
        let end = addr + size;
        let handed: Vec<(u64, u64)> =
            self.handed.range(..end).filter(|(_, &e)| e > addr).map(|(&b, &e)| (b.max(addr), e.min(end))).collect();
        let mut leftovers = Vec::new();
        for (b, e) in handed {
            let areas = self.host_areas(b, e).ok_or(MemError("reading /proc/self/maps failed", 0))?;
            leftovers.extend(areas.into_iter().filter(|&(_, _, prot, private_anonymous)| prot == libc::PROT_NONE && private_anonymous));
        }
        for (s, t, _, _) in leftovers {
            release(s, t - s);
        }
        super::release_handed(&mut self.handed, addr, end);
        Ok(())
    }

    /// Change the protection of `[addr, addr+size)`, including memory outside the reservations that
    /// the embedder mapped into the guest as it is (`Engine::map_external`).
    /// `before` holds the protections the engine recorded for the guest mappings in the range,
    /// the rest of the engine's own reservations there having no access; without it (taking over
    /// a reservation something else was mapped over) they are read from the host.
    pub fn protect(&self, addr: u64, size: u64, prot: Prot, before: Option<&[(u64, u64, Prot)]>) -> Result<(), MemError> {
        // mprotect stops at the first area it can't change without undoing the others, so what a
        // failure leaves changed is restored from these.
        let mut restore: Vec<(u64, u64, i32)> = Vec::new();
        let segments = self.segments(addr, size);
        for &(a, n, owned) in &segments {
            if let (true, Some(before)) = (owned, before) {
                let mut p = a;
                for &(b, m, old) in before {
                    let (lo, hi) = (b.max(a), (b + m).min(a + n));
                    if lo >= hi {
                        continue;
                    }
                    if p < lo {
                        restore.push((p, lo, libc::PROT_NONE));
                    }
                    restore.push((lo, hi, host_prot(old)));
                    p = hi;
                }
                if p < a + n {
                    restore.push((p, a + n, libc::PROT_NONE));
                }
            } else {
                let areas = self.host_areas(a, a + n).ok_or(MemError("reading /proc/self/maps failed", 0))?;
                restore.extend(areas.into_iter().map(|(s, t, old, _)| (s, t, old)));
            }
        }
        for (a, n, _) in segments {
            if let Err(error) = super::memory::protect(a, n as usize, prot) {
                for &(s, t, old) in &restore {
                    unsafe { libc::mprotect(s as *mut c_void, (t - s) as usize, old) };
                }
                return Err(error);
            }
        }
        Ok(())
    }
}

impl Drop for Space {
    fn drop(&mut self) {
        for (&base, reservation) in &self.res {
            release(base, reservation.size);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    static TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn vacant(size: u64) -> u64 {
        let base = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                size as usize,
                libc::PROT_NONE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(base, libc::MAP_FAILED);
        release(base as u64, size);
        base as u64
    }

    #[test]
    fn mappings_are_zeroed_and_do_not_replace_host_memory() {
        let _guard = TEST_LOCK.lock().unwrap();
        let size = PAGE * 2;
        let addr = vacant(size);
        let mut space = Space::default();
        space.map(addr, size, Prot::RW).unwrap();
        assert!(space.owns(addr));
        assert!(space.owns(addr + size - 1));

        let bytes = unsafe { core::slice::from_raw_parts_mut(addr as *mut u8, size as usize) };
        assert!(bytes.iter().all(|&byte| byte == 0));
        bytes[0] = 0x5a;
        bytes[size as usize - 1] = 0xa5;
        space.unmap(addr, size);
        assert!(!space.owns(addr));

        let occupied = unsafe {
            libc::mmap(
                core::ptr::null_mut(),
                PAGE as usize,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        assert_ne!(occupied, libc::MAP_FAILED);
        let occupied_addr = occupied as u64;
        unsafe { *(occupied_addr as *mut u8) = 0x3c };
        assert!(space.map(occupied_addr, PAGE, Prot::RW).is_err());
        assert_eq!(unsafe { *(occupied_addr as *const u8) }, 0x3c);
        release(occupied_addr, PAGE);
    }

    #[test]
    fn explicit_reservation_survives_mapping_until_released() {
        let _guard = TEST_LOCK.lock().unwrap();
        let addr = vacant(PAGE);
        let mut space = Space::default();
        space.reserve_range(addr, PAGE).unwrap();
        space.map(addr, PAGE, Prot::RW).unwrap();
        space.unmap(addr, PAGE);
        assert!(space.owns(addr));
        space.release_range(addr, PAGE);
        assert!(!space.owns(addr));
    }
}
