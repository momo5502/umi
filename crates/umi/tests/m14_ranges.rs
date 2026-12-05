//! Range-granular memory management (what an OS-level embedder needs): protect/unmap page subranges
//! of mappings, reserve address space ahead of mapping it. Addresses 0x0B80_0000..0x0D11_0000.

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
    assert_eq!(unsafe { *((host + 0x20) as *const u8) }, 9);
    assert_eq!(unsafe { *((host + 0x10) as *const u8) }, 5);
    e.protect_range(host, PAGE, Prot::R).unwrap();
    e.unmap_range(host, size as u64).unwrap();
    e.protect_range(host, PAGE, Prot::R).unwrap_err();
    assert_eq!(unsafe { *((host + 0x10) as *const u8) }, 5);
    e.map(0x0BFC_0000, PAGE, Prot::RW).unwrap();
    assert!(matches!(e.map_external(0x0BFC_0000, PAGE, Prot::RW), Err(Error::Occupied)));
}

#[test]
fn reserved_space_mapped_over_by_someone_else_becomes_external() {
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
    assert_eq!(unsafe { *(base as *const u8) }, 7);
    assert!(!e.owns(base) && e.owns(base + size));
    e.map(base + size, PAGE, Prot::RW).unwrap();
    assert!(matches!(e.map_external(base + size, size, Prot::RW), Err(Error::Occupied)));
}

#[test]
fn what_a_driver_leaves_of_a_placed_mapping_is_released_once_handed_back() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let size = 0x1_0000u64;
    // The driver unmaps its placed mapping, keeping the range reserved
    // (VK_MEMORY_UNMAP_RESERVE_BIT_EXT) or giving it up; the guest forgets the mapping whole or in
    // pieces; then the embedder hands the range back.
    for (base, keep_reserved, piecewise) in [(0x0C00_0000u64, true, false), (0x0C10_0000, false, false), (0x0C40_0000, true, true)] {
        e.reserve(base, size).unwrap();
        assert_eq!(replace(base, size as usize), base);
        e.map_external(base, size, Prot::RW).unwrap();
        if keep_reserved {
            leave_reserved(base, size as usize);
        } else {
            free(base, size as usize);
        }
        assert!(matches!(e.reclaim(base, size), Err(Error::Occupied)), "still mapped");
        if piecewise {
            e.unmap_range(base, PAGE).unwrap();
            e.unmap_range(base + PAGE, size - PAGE).unwrap();
        } else {
            e.unmap(base).unwrap();
        }
        e.reclaim(base, size).unwrap();
        assert!(is_free(base, size as usize));
    }

    // A mapping smaller than an allocation granule: the driver keeps just its pages reserved.
    let base = 0x0C50_0000u64;
    let small = 0x4000u64;
    e.reserve(base, small).unwrap();
    assert_eq!(replace(base, small as usize), base);
    e.map_external(base, small, Prot::RW).unwrap();
    leave_reserved(base, small as usize);
    e.unmap_range(base, small).unwrap();
    e.reclaim(base, small).unwrap();
    assert!(is_free(base, small as usize));

    let base = 0x0C60_0000u64;
    e.reserve(base, 2 * size).unwrap();
    free(base, 2 * size as usize);
    assert_eq!(commit_at(base, size as usize), base);
    assert_eq!(commit_at(base + size, size as usize), base + size);
    e.map_external(base, 2 * size, Prot::RW).unwrap();
    leave_reserved(base, size as usize);
    leave_reserved(base + size, size as usize);
    e.unmap_range(base, 2 * size).unwrap();
    e.reclaim(base, 2 * size).unwrap();
    assert!(is_free(base, size as usize) && is_free(base + size, size as usize));
}

#[cfg(windows)]
#[test]
fn an_allocation_with_committed_memory_stays_when_the_range_comes_back() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0C90_0000u64;
    let size = 0x1_0000u64;
    e.reserve(base, size).unwrap();
    assert_eq!(replace(base, size as usize), base);
    e.map_external(base, size, Prot::RW).unwrap();
    free(base, size as usize);
    reserve_and_commit_first_page(base, size as usize);
    e.unmap_range(base, size).unwrap();
    e.reclaim(base, size).unwrap();
    unsafe { *(base as *mut u8) = 0x5A };
    assert_eq!(unsafe { *(base as *const u8) }, 0x5A);
    free(base, size as usize);
}

#[cfg(windows)]
#[test]
fn handing_back_part_of_a_handed_range_releases_only_that_part() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0CB0_0000u64;
    let size = 0x1_0000u64;
    e.reserve(base, 2 * size).unwrap();
    free(base, 2 * size as usize);
    assert_eq!(commit_at(base, size as usize), base);
    assert_eq!(commit_at(base + size, size as usize), base + size);
    e.map_external(base, 2 * size, Prot::RW).unwrap();
    leave_reserved(base, size as usize);
    leave_reserved(base + size, size as usize);
    e.unmap_range(base, size).unwrap();
    e.reclaim(base, size).unwrap();
    assert!(is_free(base, size as usize));
    assert!(!is_free(base + size, size as usize));

    reserve_at(base, size as usize);
    e.unmap_range(base + size, size).unwrap();
    e.reclaim(base, size).unwrap();
    assert!(!is_free(base, size as usize));
    assert!(!is_free(base + size, size as usize));
    free(base, size as usize);
    e.reclaim(base + size, size).unwrap();
    assert!(is_free(base + size, size as usize));
}

#[cfg(not(windows))]
#[test]
fn a_failed_takeover_leaves_what_was_mapped_over_the_reservation_as_it_was() {
    use windows_or_linux::*;
    // A reservation replaced by the embedder's private memory and, behind it, a read-only file
    // view, which can't be made writable.
    let e = Engine::new().unwrap();
    let base = 0x0CC0_0000u64;
    let half = 0x1_0000usize;
    e.reserve(base, 2 * half as u64).unwrap();
    assert_eq!(replace(base, half), base);
    free(base + half as u64, half);
    assert_eq!(read_only_view_at(base + half as u64, half), base + half as u64);
    assert!(e.map_external(base, 2 * half as u64, Prot::RW).is_err());
    assert!(host_writable(base));
}

#[cfg(not(windows))]
#[test]
fn handing_back_part_of_a_handed_range_leaves_the_rest_the_embedders() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0CA0_0000u64;
    let size = 0x1_0000u64;
    e.reserve(base, size).unwrap();
    assert_eq!(replace(base, size as usize), base);
    let b = base + PAGE;
    e.map_external(base, size, Prot::RW).unwrap();
    e.write(b, &[0x5A]).unwrap();
    e.protect_range(b, size - PAGE, Prot::NONE).unwrap();

    leave_reserved(base, PAGE as usize);
    e.unmap_range(base, PAGE).unwrap();
    e.reclaim(base, PAGE).unwrap();
    assert!(is_free(base, PAGE as usize));
    make_readable(b, (size - PAGE) as usize);
    assert_eq!(unsafe { *(b as *const u8) }, 0x5A);

    e.unmap_range(b, size - PAGE).unwrap();
    leave_reserved(b, (size - PAGE) as usize);
    e.reclaim(b, size - PAGE).unwrap();
    assert!(is_free(b, (size - PAGE) as usize));
}

#[test]
fn a_failed_write_across_mappings_leaves_the_earlier_ones_as_they_were() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0CD0_0000u64;
    let half = 0x1_0000u64;
    e.map(base, half, Prot::R).unwrap();
    assert_eq!(read_only_view_at(base + half, half as usize), base + half);
    e.map_external(base + half, half, Prot::R).unwrap();
    assert!(e.write(base + half - 1, &[1, 2]).is_err());
    assert!(!host_writable(base + half - PAGE));
}

#[test]
fn a_failed_read_across_mappings_leaves_the_earlier_ones_as_they_were() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0CE0_0000u64;
    let half = 0x1_0000u64;
    e.map(base, half, Prot::NONE).unwrap();
    assert_eq!(commit_at(base + half, half as usize), base + half);
    e.map_external(base + half, half, Prot::NONE).unwrap();
    free(base + half, half as usize);
    let mut out = [0u8; 2];
    assert!(e.read(base + half - 1, &mut out).is_err());
    assert!(!host_readable(base + half - PAGE));
}

#[test]
fn a_range_the_engine_reserves_again_is_no_longer_handed_over() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0CF0_0000u64;
    let size = 0x1_0000u64;
    e.reserve(base, size).unwrap();
    assert_eq!(replace(base, size as usize), base);
    e.map_external(base, size, Prot::RW).unwrap();
    free(base, size as usize);
    e.unmap(base).unwrap();
    e.reserve(base, size).unwrap();
    e.reclaim(base, size).unwrap();
    assert!(!is_free(base, size as usize));
    e.map(base, PAGE, Prot::RW).unwrap();
}

#[cfg(not(windows))]
#[test]
fn a_range_stays_handed_over_when_the_host_mappings_cannot_be_read() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0D10_0000u64;
    let size = 0x1_0000u64;
    e.reserve(base, size).unwrap();
    assert_eq!(replace(base, size as usize), base);
    e.map_external(base, size, Prot::RW).unwrap();
    leave_reserved(base, size as usize);
    e.unmap(base).unwrap();
    e.fail_next_host_query();
    assert!(matches!(e.reclaim(base, size), Err(Error::Host(_))));
    assert!(!is_free(base, size as usize));
    e.reclaim(base, size).unwrap();
    assert!(is_free(base, size as usize));
}

#[cfg(windows)]
#[test]
fn one_allocation_over_two_handed_reservations_is_released_when_handed_back() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0D00_0000u64;
    let size = 0x1_0000u64;
    e.reserve(base, size).unwrap();
    e.reserve(base + size, size).unwrap();
    free(base, 0);
    free(base + size, 0);
    assert_eq!(commit_at(base, 2 * size as usize), base);
    e.map_external(base, 2 * size, Prot::RW).unwrap();
    leave_reserved(base, 2 * size as usize);
    e.unmap_range(base, 2 * size).unwrap();
    e.reclaim(base, 2 * size).unwrap();
    assert!(is_free(base, size as usize) && is_free(base + size, size as usize));
}

#[test]
fn the_embedders_own_memory_stays_until_it_hands_the_range_back() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0C70_0000u64;
    let size = 0x1_0000u64;
    e.reserve(base, size).unwrap();
    assert_eq!(replace(base, size as usize), base);
    e.map_external(base, size, Prot::RW).unwrap();
    e.write(base, &[0x5A]).unwrap();
    e.protect_range(base, size, Prot::NONE).unwrap();
    e.unmap_range(base, size).unwrap();
    make_readable(base, size as usize);
    assert_eq!(unsafe { *(base as *const u8) }, 0x5A);
}

#[cfg(not(windows))]
#[test]
fn a_failed_protection_change_leaves_every_area_as_it_was() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0C80_0000u64;
    let half = 0x1_0000usize;
    // A: private memory; B right behind it: a shared view of a file opened read-only, which can't
    // be made writable.
    assert_eq!(commit_at(base, half), base);
    assert_eq!(read_only_view_at(base + half as u64, half), base + half as u64);
    e.map_external(base, 2 * half as u64, Prot::R).unwrap();
    assert!(e.protect_range(base, 2 * half as u64, Prot::RW).is_err());
    assert!(!host_writable(base));
}

#[cfg(windows)]
#[test]
fn a_failed_protection_change_leaves_every_allocation_as_it_was() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0C20_0000u64;
    let half = 0x1_0000usize;
    // A: committed memory; B right behind it: a read-only view of a section, which can't be made
    // writable.
    assert_eq!(commit_at(base, half), base);
    assert_eq!(read_only_view_at(base + half as u64, half), base + half as u64);
    e.map_external(base, 2 * half as u64, Prot::R).unwrap();
    assert!(e.protect_range(base, 2 * half as u64, Prot::RW).is_err());
    assert_eq!(host_protection(base), PAGE_READONLY);
}

#[cfg(windows)]
#[test]
fn a_reservation_replaced_by_two_allocations_can_be_taken_over() {
    use windows_or_linux::*;
    let e = Engine::new().unwrap();
    let base = 0x0C30_0000u64;
    let half = 0x1_0000usize;
    e.reserve(base, 2 * half as u64).unwrap();
    free(base, 2 * half);
    assert_eq!(commit_at(base, half), base);
    assert_eq!(commit_at(base + half as u64, half), base + half as u64);
    e.map_external(base, 2 * half as u64, Prot::R).unwrap();
    assert_eq!(host_protection(base), PAGE_READONLY);
    assert_eq!(host_protection(base + half as u64), PAGE_READONLY);
}

#[cfg(windows)]
mod windows_or_linux {
    use core::ptr::null;
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    pub use windows_sys::Win32::System::Memory::PAGE_READONLY;
    use windows_sys::Win32::System::Memory::*;

    /// Replace the engine's reservation at `addr` with an allocation of our own, behind its back.
    pub fn replace(addr: u64, size: usize) -> u64 {
        free(addr, 0);
        commit_at(addr, size)
    }

    pub fn commit_at(addr: u64, size: usize) -> u64 {
        unsafe { VirtualAlloc(addr as *const _, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as u64 }
    }

    pub fn read_only_view_at(addr: u64, size: usize) -> u64 {
        // Declared here: windows-sys has it only with the Win32_Security feature.
        extern "system" {
            fn CreateFileMappingW(
                file: windows_sys::Win32::Foundation::HANDLE,
                attributes: *const core::ffi::c_void,
                protect: u32,
                size_high: u32,
                size_low: u32,
                name: *const u16,
            ) -> windows_sys::Win32::Foundation::HANDLE;
        }
        unsafe {
            let section = CreateFileMappingW(INVALID_HANDLE_VALUE, null(), PAGE_READONLY, 0, size as u32, null());
            assert!(!section.is_null());
            MapViewOfFileEx(section, FILE_MAP_READ, 0, 0, size, addr as *const _).Value as u64
        }
    }

    pub fn leave_reserved(addr: u64, size: usize) {
        free(addr, 0);
        assert_eq!(unsafe { VirtualAlloc(addr as *const _, size, MEM_RESERVE, PAGE_NOACCESS) } as u64, addr);
    }

    pub fn free(addr: u64, _size: usize) {
        assert_ne!(unsafe { VirtualFree(addr as *mut _, 0, MEM_RELEASE) }, 0);
    }

    fn query(addr: u64) -> MEMORY_BASIC_INFORMATION {
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
        assert_ne!(unsafe { VirtualQuery(addr as *const _, &mut info, core::mem::size_of_val(&info)) }, 0);
        info
    }

    pub fn host_protection(addr: u64) -> u32 {
        query(addr).Protect
    }

    pub fn host_writable(addr: u64) -> bool {
        host_protection(addr) == PAGE_READWRITE
    }

    pub fn host_readable(addr: u64) -> bool {
        host_protection(addr) != PAGE_NOACCESS
    }

    pub fn is_free(addr: u64, _size: usize) -> bool {
        query(addr).State == MEM_FREE
    }

    pub fn alloc(size: usize) -> u64 {
        unsafe { VirtualAlloc(null(), size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) as u64 }
    }

    pub fn reserve_at(addr: u64, size: usize) {
        assert_eq!(unsafe { VirtualAlloc(addr as *const _, size, MEM_RESERVE, PAGE_NOACCESS) } as u64, addr);
    }

    pub fn reserve_and_commit_first_page(addr: u64, size: usize) {
        assert_eq!(unsafe { VirtualAlloc(addr as *const _, size, MEM_RESERVE, PAGE_NOACCESS) } as u64, addr);
        assert_eq!(unsafe { VirtualAlloc(addr as *const _, 0x1000, MEM_COMMIT, PAGE_READWRITE) } as u64, addr);
    }

    pub fn make_readable(addr: u64, size: usize) {
        let mut old = 0;
        assert_ne!(unsafe { VirtualProtect(addr as *const _, size, PAGE_READONLY, &mut old) }, 0);
    }
}

#[cfg(not(windows))]
mod windows_or_linux {
    use core::ptr::null_mut;

    fn map(addr: u64, size: usize, prot: i32, fixed: i32) -> u64 {
        unsafe { libc::mmap(addr as *mut _, size, prot, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | fixed, -1, 0) as u64 }
    }

    /// Replace the engine's reservation at `addr` with a mapping of our own, behind its back.
    pub fn replace(addr: u64, size: usize) -> u64 {
        map(addr, size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_FIXED)
    }

    pub fn leave_reserved(addr: u64, size: usize) {
        assert_eq!(map(addr, size, libc::PROT_NONE, libc::MAP_FIXED), addr);
    }

    pub fn free(addr: u64, size: usize) {
        assert_eq!(unsafe { libc::munmap(addr as *mut _, size) }, 0);
    }

    pub fn is_free(addr: u64, size: usize) -> bool {
        let got = map(addr, size, libc::PROT_NONE, libc::MAP_FIXED_NOREPLACE);
        if got == libc::MAP_FAILED as u64 {
            return false;
        }
        free(got, size);
        got == addr
    }

    pub fn alloc(size: usize) -> u64 {
        map(null_mut::<u8>() as u64, size, libc::PROT_READ | libc::PROT_WRITE, 0)
    }

    pub fn commit_at(addr: u64, size: usize) -> u64 {
        map(addr, size, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_FIXED_NOREPLACE)
    }

    pub fn make_readable(addr: u64, size: usize) {
        assert_eq!(unsafe { libc::mprotect(addr as *mut _, size, libc::PROT_READ) }, 0);
    }

    pub fn read_only_view_at(addr: u64, size: usize) -> u64 {
        let path = std::env::temp_dir().join(format!("umi-m14-{}-{addr:x}", std::process::id()));
        std::fs::write(&path, vec![0u8; size]).unwrap();
        let file = std::fs::File::open(&path).unwrap();
        let fd = std::os::fd::AsRawFd::as_raw_fd(&file);
        let got = unsafe { libc::mmap(addr as *mut _, size, libc::PROT_READ, libc::MAP_SHARED | libc::MAP_FIXED_NOREPLACE, fd, 0) as u64 };
        let _ = std::fs::remove_file(&path);
        got
    }

    fn host_permits(addr: u64, index: usize, flag: u8) -> bool {
        let maps = std::fs::read_to_string("/proc/self/maps").unwrap();
        maps.lines().any(|line| {
            let mut fields = line.split_ascii_whitespace();
            let (range, perms) = (fields.next().unwrap(), fields.next().unwrap());
            let (start, stop) = range.split_once('-').unwrap();
            let (start, stop) = (u64::from_str_radix(start, 16).unwrap(), u64::from_str_radix(stop, 16).unwrap());
            (start..stop).contains(&addr) && perms.as_bytes()[index] == flag
        })
    }

    pub fn host_writable(addr: u64) -> bool {
        host_permits(addr, 1, b'w')
    }

    pub fn host_readable(addr: u64) -> bool {
        host_permits(addr, 0, b'r')
    }
}

#[cfg(not(windows))]
#[test]
fn writing_writable_external_memory_needs_no_protection_change() {
    use windows_or_linux::*;
    // Changing the protection of external memory reads the host's mappings first; a write into
    // memory the guest can write already needs neither.
    let e = Engine::new().unwrap();
    let size = 0x1_0000u64;
    let host = alloc(size as usize);
    e.map_external(host, size, Prot::RW).unwrap();
    e.fail_next_host_query();
    e.write(host + 8, &[0x5A]).unwrap();
    assert_eq!(unsafe { *((host + 8) as *const u8) }, 0x5A);
    e.unmap(host).unwrap();
    free(host, size as usize);
}
