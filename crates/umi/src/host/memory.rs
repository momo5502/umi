//! Host virtual-memory primitives (Windows).

use crate::state::Prot;
use windows_sys::Win32::System::Memory::*;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Host caches stay at or above this address, leaving the low range guests (and 32-bit images) use
/// most; guest code from address 0 up is still within the translator's reach of it.
const LOW_CACHE_FLOOR: u64 = 0x3000_0000;

#[derive(Debug)]
pub struct MemError(pub &'static str, pub u32);

fn last_error() -> u32 {
    unsafe { windows_sys::Win32::Foundation::GetLastError() }
}

/// Host protection for guest memory. Guest code never executes in place (it runs from the
/// cache), so guest pages are never host-executable.
pub(crate) fn host_prot(p: Prot) -> u32 {
    match (p.contains(Prot::R) || p.contains(Prot::X), p.contains(Prot::W)) {
        (_, true) => PAGE_READWRITE,
        (true, false) => PAGE_READONLY,
        (false, false) => PAGE_NOACCESS,
    }
}

pub fn protect(addr: u64, size: usize, prot: Prot) -> Result<(), MemError> {
    let mut old = 0;
    if unsafe { VirtualProtect(addr as *const _, size, host_prot(prot), &mut old) } == 0 {
        return Err(MemError("VirtualProtect failed", last_error()));
    }
    Ok(())
}


/// An RWX region below 2 GiB for code cache, context blocks and IBL tables (strategy C2).
pub struct LowRegion {
    pub base: u64,
    pub size: usize,
}

impl LowRegion {
    pub fn new(size: usize) -> Result<Self, MemError> {
        let mut req = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: LOW_CACHE_FLOOR as *mut _,
            HighestEndingAddress: 0x7FFF_FFFF as *mut _,
            Alignment: 0,
        };
        let mut param = MEM_EXTENDED_PARAMETER::default();
        param.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        param.Anonymous2.Pointer = (&mut req as *mut MEM_ADDRESS_REQUIREMENTS).cast();
        let p = unsafe {
            VirtualAlloc2(GetCurrentProcess(), core::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE, &mut param, 1)
        };
        if p.is_null() {
            return Err(MemError("no RWX region below 2 GiB", last_error()));
        }
        Ok(Self { base: p as u64, size })
    }
}

impl Drop for LowRegion {
    fn drop(&mut self) {
        unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
    }
}

/// An RWX region within +-1 GiB of `center`, for code caches near far guest code (so RIP-relative
/// operands keep their reach).
pub struct NearRegion {
    pub base: u64,
    pub size: usize,
}

impl NearRegion {
    pub fn new(center: u64, size: usize) -> Result<Self, MemError> {
        const GIB: u64 = 1 << 30;
        let lo = center.saturating_sub(GIB).max(LOW_CACHE_FLOOR) & !0xFFFF;
        // HighestEndingAddress must be one below an allocation-granularity (64 KiB) boundary.
        let hi = (center.saturating_add(GIB).min(0x7FFF_FFFF_0000) & !0xFFFF) - 1;
        let mut req = MEM_ADDRESS_REQUIREMENTS { LowestStartingAddress: lo as *mut _, HighestEndingAddress: hi as *mut _, Alignment: 0 };
        let mut param = MEM_EXTENDED_PARAMETER::default();
        param.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        param.Anonymous2.Pointer = (&mut req as *mut MEM_ADDRESS_REQUIREMENTS).cast();
        let p = unsafe {
            VirtualAlloc2(GetCurrentProcess(), core::ptr::null(), size, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE, &mut param, 1)
        };
        if p.is_null() {
            return Err(MemError("no RWX region near the guest code", last_error()));
        }
        Ok(Self { base: p as u64, size })
    }
}

impl Drop for NearRegion {
    fn drop(&mut self) {
        unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
    }
}

/// Bump allocator over a sub-range of a `LowRegion`.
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

/// Whether `[addr, addr+len)` is committed host memory with an executable protection.
pub fn host_executable(addr: u64, len: u64) -> bool {
    let mut a = addr;
    while a < addr + len {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        if unsafe { VirtualQuery(a as *const _, &mut mbi, core::mem::size_of_val(&mbi)) } == 0 || mbi.State != MEM_COMMIT {
            return false;
        }
        let exec = PAGE_EXECUTE | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY;
        if mbi.Protect & exec == 0 || mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0 {
            return false;
        }
        a = mbi.BaseAddress as u64 + mbi.RegionSize as u64;
    }
    true
}

/// Whether `[addr, addr+len)` is committed, host-readable memory.
pub fn host_readable(addr: u64, len: u64) -> bool {
    let Some(end) = addr.checked_add(len) else { return false };
    let mut a = addr;
    while a < end {
        let mut mbi: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        if unsafe { VirtualQuery(a as *const _, &mut mbi, core::mem::size_of_val(&mbi)) } == 0 || mbi.State != MEM_COMMIT {
            return false;
        }
        if mbi.Protect & (PAGE_GUARD | PAGE_NOACCESS) != 0 || mbi.Protect == 0 {
            return false;
        }
        a = mbi.BaseAddress as u64 + mbi.RegionSize as u64;
    }
    true
}

pub fn flush_icache(addr: u64, size: usize) {
    unsafe {
        windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache(GetCurrentProcess(), addr as *const _, size);
    }
}
