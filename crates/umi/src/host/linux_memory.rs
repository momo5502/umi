//! Host virtual-memory primitives (Linux x86-64).

use crate::state::Prot;
use core::ffi::c_void;
use std::sync::atomic::{compiler_fence, Ordering};

const LOW_CACHE_FLOOR: u64 = 0x3000_0000;
const MAX_USER_ADDRESS: u64 = 0x7fff_ffff_0000;

#[derive(Debug)]
pub struct MemError(pub &'static str, pub u32);

fn errno() -> u32 {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0) as u32
}

pub(crate) fn host_prot(p: Prot) -> i32 {
    let mut out = libc::PROT_NONE;
    if p.contains(Prot::R) || p.contains(Prot::X) {
        out |= libc::PROT_READ;
    }
    if p.contains(Prot::W) {
        out |= libc::PROT_WRITE;
    }
    out
}

pub fn protect(addr: u64, size: usize, prot: Prot) -> Result<(), MemError> {
    if unsafe { libc::mprotect(addr as *mut c_void, size, host_prot(prot)) } != 0 {
        return Err(MemError("mprotect failed", errno()));
    }
    Ok(())
}

fn map_at(addr: u64, size: usize, flags: i32) -> Result<u64, MemError> {
    let p = unsafe {
        libc::mmap(
            addr as *mut c_void,
            size,
            libc::PROT_READ | libc::PROT_WRITE | libc::PROT_EXEC,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | flags,
            -1,
            0,
        )
    };
    if p == libc::MAP_FAILED {
        return Err(MemError("mmap failed", errno()));
    }
    Ok(p as u64)
}

/// An RWX region below 2 GiB for code cache, context blocks and IBL tables.
pub struct LowRegion {
    pub base: u64,
    pub size: usize,
}

impl LowRegion {
    pub fn new(size: usize) -> Result<Self, MemError> {
        for _ in 0..32 {
            let base = map_at(0, size, libc::MAP_32BIT)?;
            let end = base.saturating_add(size as u64);
            if base >= LOW_CACHE_FLOOR && end <= 0x8000_0000 {
                return Ok(Self { base, size });
            }
            unsafe { libc::munmap(base as *mut c_void, size) };
        }
        Err(MemError("no RWX region below 2 GiB", libc::ENOMEM as u32))
    }
}

impl Drop for LowRegion {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.base as *mut c_void, self.size) };
    }
}

/// An RWX region within +-1 GiB of `center`, for caches near far guest code.
pub struct NearRegion {
    pub base: u64,
    pub size: usize,
}

impl NearRegion {
    pub fn new(center: u64, size: usize) -> Result<Self, MemError> {
        const GIB: u64 = 1 << 30;
        const ALIGN: u64 = 0x1_0000;
        let size64 = size as u64;
        let lo = center.saturating_sub(GIB).max(LOW_CACHE_FLOOR);
        let hi = center.saturating_add(GIB).min(MAX_USER_ADDRESS);
        if hi.saturating_sub(lo) < size64 {
            return Err(MemError(
                "no RWX region near the guest code",
                libc::ENOMEM as u32,
            ));
        }
        let center_base = center.saturating_sub(size64 / 2) & !(ALIGN - 1);
        let attempts = (GIB / ALIGN) as usize;
        for step in 0..=attempts {
            let distance = step as u64 * ALIGN;
            let candidates = [
                center_base.saturating_sub(distance),
                center_base.saturating_add(distance),
            ];
            for base in candidates {
                if base < lo || base.checked_add(size64).is_none_or(|end| end > hi) {
                    continue;
                }
                match map_at(base, size, libc::MAP_FIXED_NOREPLACE) {
                    Ok(got) => return Ok(Self { base: got, size }),
                    Err(MemError(_, code)) if code == libc::EEXIST as u32 => {}
                    Err(_) => {}
                }
            }
        }
        Err(MemError(
            "no RWX region near the guest code",
            libc::ENOMEM as u32,
        ))
    }
}

impl Drop for NearRegion {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.base as *mut c_void, self.size) };
    }
}

pub struct Bump {
    pub lo: u64,
    pub hi: u64,
    pub next: u64,
}

impl Bump {
    pub fn new(lo: u64, hi: u64) -> Self {
        Self { lo, hi, next: lo }
    }

    pub fn alloc(&mut self, size: usize, align: u64) -> Option<u64> {
        let start = (self.next + align - 1) & !(align - 1);
        let end = start.checked_add(size as u64)?;
        if end > self.hi {
            return None;
        }
        self.next = end;
        Some(start)
    }

    pub fn reset(&mut self) {
        self.next = self.lo;
    }
}

pub fn host_executable(addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else {
        return false;
    };
    if len == 0 {
        return true;
    }
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else {
        return false;
    };
    let mut current = addr;
    for line in maps.lines() {
        let mut fields = line.split_whitespace();
        let Some(range) = fields.next() else { continue };
        let Some(perms) = fields.next() else { continue };
        let Some((lo, hi)) = range.split_once('-') else {
            continue;
        };
        let (Ok(lo), Ok(hi)) = (u64::from_str_radix(lo, 16), u64::from_str_radix(hi, 16)) else {
            continue;
        };
        if hi <= current {
            continue;
        }
        if lo > current || perms.as_bytes().get(2).is_none_or(|&b| b != b'x') {
            return false;
        }
        current = hi.min(end);
        if current == end {
            return true;
        }
    }
    false
}

/// Whether `[addr, addr+len)` is mapped, host-readable memory.
pub fn host_readable(addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else { return false };
    if len == 0 {
        return true;
    }
    let Ok(maps) = std::fs::read_to_string("/proc/self/maps") else { return false };
    let mut current = addr;
    for line in maps.lines() {
        let mut fields = line.split_whitespace();
        let (Some(range), Some(perms)) = (fields.next(), fields.next()) else { continue };
        let Some((lo, hi)) = range.split_once('-') else { continue };
        let (Ok(lo), Ok(hi)) = (u64::from_str_radix(lo, 16), u64::from_str_radix(hi, 16)) else { continue };
        if hi <= current {
            continue;
        }
        if lo > current || perms.as_bytes().first() != Some(&b'r') {
            return false;
        }
        current = hi.min(end);
        if current == end {
            return true;
        }
    }
    false
}

pub fn flush_icache(_addr: u64, _size: usize) {
    // x86 has coherent instruction and data caches; the compiler barrier orders patch stores.
    compiler_fence(Ordering::SeqCst);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_regions_are_executable_and_in_range() {
        let low = LowRegion::new(0x1_0000).unwrap();
        assert!(low.base >= LOW_CACHE_FLOOR);
        assert!(low.base + low.size as u64 <= 0x8000_0000);
        assert!(host_executable(low.base, low.size as u64));

        let center = cache_regions_are_executable_and_in_range as *const () as u64;
        let near = NearRegion::new(center, 0x1_0000).unwrap();
        assert!(near.base >= center.saturating_sub(1 << 30));
        assert!(near.base + near.size as u64 <= center.saturating_add(1 << 30));
        assert!(host_executable(near.base, near.size as u64));

        let stack_byte = 0u8;
        assert!(!host_executable(&stack_byte as *const u8 as u64, 1));
        assert!(host_executable(u64::MAX, 0));
    }
}
