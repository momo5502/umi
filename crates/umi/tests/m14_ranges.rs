//! Range-granular memory management (what an OS-level embedder needs): protect/unmap page subranges
//! of mappings, reserve address space ahead of mapping it. Addresses 0x0B80_0000..0x0BF0_0000.

use iced_x86::code_asm::*;
use umi::{reg, Access, Engine, Error, Exit, Fault, Prot, Vcpu};

const PAGE: u64 = 0x1000;

#[test]
fn protect_a_page_inside_a_mapping() {
    let e = Engine::new().unwrap();
    let base = 0x0B80_0000;
    e.map(base, 4 * PAGE, Prot::RW).unwrap();
    e.protect_range(base + PAGE, PAGE, Prot::R).unwrap();
    // Host writes ignore guest protection; guest stores see it.
    e.write(base + PAGE, &[1]).unwrap();
    let code = 0x0B81_0000;
    e.map(code, PAGE, Prot::RX).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(rax, base).unwrap();
    a.mov(byte_ptr(rax), 1).unwrap();
    a.mov(byte_ptr(rax + 0x2000), 3).unwrap();
    a.mov(byte_ptr(rax + 0x1000), 2).unwrap();
    a.syscall().unwrap();
    e.write(code, &a.assemble(code).unwrap()).unwrap();
    e.map(0x0B82_0000, 0x1_0000, Prot::RW).unwrap();
    let mut cpu = Vcpu::new(&e).unwrap();
    // Faults are delivered on the guest stack (the native-stack contract): it must be mapped.
    cpu.state_mut().gpr[reg::RSP] = 0x0B82_FF00;
    cpu.state_mut().rip = code;
    let fault = cpu.run();
    assert!(
        matches!(fault, Exit::Fault { fault: Fault::Access { addr, access: Access::Write }, .. } if addr == base + PAGE),
        "{fault:?}"
    );
    let mut b = [0u8; 1];
    e.read(base + 2 * PAGE, &mut b).unwrap();
    assert_eq!(b[0], 3, "neighbours keep their protection");
    // Back to RW: the store goes through.
    e.protect_range(base, 4 * PAGE, Prot::RW).unwrap();
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    e.read(base + PAGE, &mut b).unwrap();
    assert_eq!(b[0], 2);
}

#[test]
fn protect_across_adjacent_mappings_and_holes() {
    let e = Engine::new().unwrap();
    let base = 0x0B90_0000;
    e.map(base, 2 * PAGE, Prot::RW).unwrap();
    e.map(base + 2 * PAGE, 2 * PAGE, Prot::RW).unwrap();
    e.protect_range(base + PAGE, 2 * PAGE, Prot::R).unwrap();
    assert!(matches!(e.protect_range(base, 8 * PAGE, Prot::R), Err(Error::NotMapped)), "a hole");
}

#[test]
fn unmap_the_middle_of_a_mapping() {
    let e = Engine::new().unwrap();
    let base = 0x0BA0_0000;
    e.map(base, 4 * PAGE, Prot::RW).unwrap();
    e.write(base, &[7]).unwrap();
    e.write(base + 3 * PAGE, &[8]).unwrap();
    e.unmap_range(base + PAGE, 2 * PAGE).unwrap();
    let mut b = [0u8; 1];
    e.read(base, &mut b).unwrap();
    assert_eq!(b[0], 7);
    e.read(base + 3 * PAGE, &mut b).unwrap();
    assert_eq!(b[0], 8);
    assert!(e.read(base + PAGE, &mut b).is_err());
    // The hole can be mapped again.
    e.map(base + PAGE, PAGE, Prot::R).unwrap();
    e.unmap_range(base, 4 * PAGE).unwrap();
    assert!(e.read(base, &mut b).is_err());
    // Unmapping nothing is fine.
    e.unmap_range(base, 4 * PAGE).unwrap();
}

#[test]
fn reserved_space_stays_ours_until_released() {
    let e = Engine::new().unwrap();
    let base = 0x0BB0_0000;
    e.reserve(base, 0x4_0000).unwrap();
    assert!(e.owns(base) && e.owns(base + 0x3_FFFF) && !e.owns(base + 0x4_0000));
    // Mapping and unmapping inside keeps the reservation.
    e.map(base + 0x1_0000, PAGE, Prot::RW).unwrap();
    e.unmap_range(base + 0x1_0000, PAGE).unwrap();
    assert!(e.owns(base + 0x1_0000));
    e.release(base, 0x4_0000);
    assert!(!e.owns(base));
    // Released space is the host's again: something else can be mapped there.
    e.map(base, PAGE, Prot::RW).unwrap();
}

#[test]
fn partial_release_keeps_the_rest() {
    let e = Engine::new().unwrap();
    let base = 0x0BC0_0000;
    e.reserve(base, 0x4_0000).unwrap();
    e.release(base + 0x1_0000, 0x1_0000);
    assert!(e.owns(base));
    assert!(e.owns(base + 0x2_0000));
    // The released part can be reserved and mapped again; the host gets the space back only once
    // all of the reservation is released.
    e.reserve(base + 0x1_0000, 0x1_0000).unwrap();
    e.map(base + 0x1_0000, PAGE, Prot::RW).unwrap();
    e.unmap_range(base + 0x1_0000, PAGE).unwrap();
    e.release(base, 0x4_0000);
    assert!(!e.owns(base) && !e.owns(base + 0x2_0000));
}

#[test]
fn guest_code_on_a_split_mapping_is_invalidated() {
    let e = Engine::new().unwrap();
    let code = 0x0BD0_0000;
    e.map(code, 2 * PAGE, Prot::RX).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(eax, 1).unwrap();
    a.syscall().unwrap();
    e.write(code + PAGE, &a.assemble(code + PAGE).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&e).unwrap();
    e.map(0x0BD1_0000, 0x1_0000, Prot::RW).unwrap();
    cpu.state_mut().gpr[reg::RSP] = 0x0BD1_FF00;
    cpu.state_mut().rip = code + PAGE;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    e.protect_range(code + PAGE, PAGE, Prot::R).unwrap();
    cpu.state_mut().rip = code + PAGE;
    assert!(
        matches!(cpu.run(), Exit::Fault { fault: Fault::Access { access: Access::Execute, .. }, .. }),
        "a translation of a page that lost execute permission must not run"
    );
}

#[test]
fn host_accesses_span_adjacent_mappings_and_ignore_guest_protection() {
    let e = Engine::new().unwrap();
    let base = 0x0BE0_0000;
    // An image-like layout: header R, code RX, data no-access.
    e.map(base, PAGE, Prot::R).unwrap();
    e.map(base + PAGE, PAGE, Prot::RX).unwrap();
    e.map(base + 2 * PAGE, PAGE, Prot::NONE).unwrap();
    let data: Vec<u8> = (0..3 * PAGE).map(|i| i as u8).collect();
    e.write(base, &data).unwrap();
    let mut out = vec![0u8; data.len()];
    e.read(base, &mut out).unwrap();
    assert_eq!(out, data);
    // A hole still fails.
    assert!(e.read(base + 2 * PAGE, &mut vec![0u8; 2 * PAGE as usize]).is_err());
}

#[test]
fn owned_ranges_list_reservations_in_a_window() {
    let e = Engine::new().unwrap();
    let base = 0x0BF0_0000;
    e.reserve(base, 0x2_0000).unwrap();
    e.map(base + 0x4_0000, PAGE, Prot::RW).unwrap();
    let owned = e.owned_ranges(base + 0x1000, base + 0x5_0000);
    assert_eq!(owned.first().unwrap().0, base);
    assert!(owned.iter().any(|&(lo, hi)| lo <= base + 0x4_0000 && base + 0x4_1000 <= hi));
    assert!(owned.iter().all(|&(lo, hi)| lo < base + 0x5_0000 && hi > base + 0x1000));
    assert!(e.owned_ranges(base + 0x8_0000, base + 0x9_0000).is_empty());
    assert!(e.owned_ranges(base + 0x1000, base).is_empty(), "a reversed window is empty");
}

#[test]
fn external_memory_is_guest_memory_in_place_and_never_freed() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let size = 0x2_0000;
    let host = alloc(size);
    e.map_external(host, size as u64, Prot::RW).unwrap();
    e.write(host + 0x10, &[5]).unwrap();
    // A guest store lands in the embedder's memory.
    let code = 0x0BF8_0000;
    e.map(code, PAGE, Prot::RX).unwrap();
    e.map(code + 0x1_0000, 0x1_0000, Prot::RW).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(rax, host).unwrap();
    a.mov(byte_ptr(rax + 0x20), 9).unwrap();
    a.syscall().unwrap();
    e.write(code, &a.assemble(code).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&e).unwrap();
    cpu.state_mut().gpr[reg::RSP] = code + 0x1_FF00;
    cpu.state_mut().rip = code;
    assert!(matches!(cpu.run(), Exit::Syscall { .. }));
    // SAFETY: the test's own allocation.
    assert_eq!(unsafe { *((host + 0x20) as *const u8) }, 9);
    assert_eq!(unsafe { *((host + 0x10) as *const u8) }, 5);
    e.protect_range(host, PAGE, Prot::R).unwrap();
    e.unmap_range(host, size as u64).unwrap();
    // Still the embedder's: readable after the guest forgot it.
    e.protect_range(host, PAGE, Prot::R).unwrap_err();
    assert_eq!(unsafe { *((host + 0x10) as *const u8) }, 5);
    // Memory the engine maps can't be claimed as external.
    e.map(0x0BFC_0000, PAGE, Prot::RW).unwrap();
    assert!(matches!(e.map_external(0x0BFC_0000, PAGE, Prot::RW), Err(Error::Occupied)));
}

#[test]
fn reserved_space_mapped_over_by_someone_else_becomes_external() {
    // As with a driver's placed mapping: reserve, have the space replaced, then map it in.
    let e = Engine::new().unwrap();
    let base = 0x0BE8_0000;
    let size = 0x1_0000u64;
    e.reserve(base, size).unwrap();
    assert!(e.owns(base));
    let host = windows_or_linux::replace(base, size as usize);
    assert_eq!(host, base);
    e.reserve(base + size, size).unwrap();
    e.map_external(base, size, Prot::RW).unwrap();
    e.write(base, &[7]).unwrap();
    // SAFETY: the test's own allocation.
    assert_eq!(unsafe { *(base as *const u8) }, 7);
    assert!(!e.owns(base) && e.owns(base + size));
    // A reservation holding guest pages stays the engine's.
    e.map(base + size, PAGE, Prot::RW).unwrap();
    assert!(matches!(e.map_external(base + size, size, Prot::RW), Err(Error::Occupied)));
}

#[cfg(windows)]
mod windows_or_linux {
    /// Replace the engine's reservation at `addr` with an allocation of our own, behind its back.
    pub fn replace(addr: u64, size: usize) -> u64 {
        extern "system" {
            fn VirtualAlloc(addr: *mut core::ffi::c_void, size: usize, kind: u32, prot: u32) -> *mut core::ffi::c_void;
            fn VirtualFree(addr: *mut core::ffi::c_void, size: usize, kind: u32) -> i32;
        }
        // SAFETY: frees the engine's page-less reservation (MEM_RELEASE) and commits RW memory in its place.
        unsafe {
            VirtualFree(addr as *mut _, 0, 0x8000);
            VirtualAlloc(addr as *mut _, size, 0x3000, 0x04) as u64
        }
    }

    pub fn alloc(size: usize) -> u64 {
        extern "system" {
            fn VirtualAlloc(addr: *mut core::ffi::c_void, size: usize, kind: u32, prot: u32) -> *mut core::ffi::c_void;
        }
        // SAFETY: a fresh committed RW allocation.
        unsafe { VirtualAlloc(core::ptr::null_mut(), size, 0x3000, 0x04) as u64 }
    }
}

#[cfg(not(windows))]
mod windows_or_linux {
    /// Replace the engine's reservation at `addr` with a mapping of our own, behind its back.
    pub fn replace(addr: u64, size: usize) -> u64 {
        extern "C" {
            fn mmap(addr: *mut core::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut core::ffi::c_void;
        }
        // PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED.
        // SAFETY: maps over the engine's page-less reservation, as a placed driver mapping does.
        unsafe { mmap(addr as *mut _, size, 3, 0x02 | 0x20 | 0x10, -1, 0) as u64 }
    }

    pub fn alloc(size: usize) -> u64 {
        let layout = std::alloc::Layout::from_size_align(size, 0x1_0000).unwrap();
        // SAFETY: a fresh, suitably aligned allocation (never freed: the test process ends).
        unsafe { std::alloc::alloc_zeroed(layout) as u64 }
    }
}
