//! Page-granular guest mappings over platform host reservations. Ranges 0x0C00_0000..0x0CF0_0000.

use iced_x86::code_asm::*;
use umi::{reg, Access, Engine, Error, Exit, Fault, Prot, Vcpu};
#[cfg(windows)]
use windows_sys::Win32::System::Memory::{
    MEM_FREE, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc, VirtualFree, VirtualQuery,
    MEMORY_BASIC_INFORMATION,
};

#[cfg(windows)]
fn host_reserve(addr: u64, size: usize) {
    assert_eq!(
        unsafe { VirtualAlloc(addr as *const _, size, MEM_RESERVE, PAGE_NOACCESS) } as u64,
        addr
    );
}

#[cfg(target_os = "linux")]
fn host_reserve(addr: u64, size: usize) {
    let got = unsafe {
        libc::mmap(
            addr as *mut _,
            size,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    assert_eq!(got as u64, addr);
}

#[cfg(windows)]
fn host_release(addr: u64, _size: usize) {
    assert_ne!(unsafe { VirtualFree(addr as *mut _, 0, MEM_RELEASE) }, 0);
}

#[cfg(target_os = "linux")]
fn host_release(addr: u64, size: usize) {
    assert_eq!(unsafe { libc::munmap(addr as *mut _, size) }, 0);
}

#[cfg(windows)]
fn host_free(addr: u64) -> bool {
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { core::mem::zeroed() };
    unsafe { VirtualQuery(addr as *const _, &mut info, core::mem::size_of_val(&info)) };
    info.State == MEM_FREE
}

#[cfg(target_os = "linux")]
fn host_free(addr: u64) -> bool {
    let got = unsafe {
        libc::mmap(
            addr as *mut _,
            0x1000,
            libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE,
            -1,
            0,
        )
    };
    if got == libc::MAP_FAILED {
        false
    } else {
        host_release(got as u64, 0x1000);
        true
    }
}

#[test]
fn neighbours_in_one_granule_keep_their_own_protection() {
    let g = 0x0C00_0000u64;
    let engine = Engine::new().unwrap();
    let (code, data, ro, stack) = (g + 0x1000, g + 0x2000, g + 0x3000, g + 0x8000);
    engine.map(code, 0x1000, Prot::RX).unwrap();
    engine.map(data, 0x1000, Prot::RW).unwrap();
    engine.map(ro, 0x1000, Prot::R).unwrap();
    engine.map(stack, 0x2000, Prot::RW).unwrap();
    engine.write(ro, &5u64.to_le_bytes()).unwrap();
    let mut a = CodeAssembler::new(64).unwrap();
    a.mov(rax, qword_ptr(ro)).unwrap();
    a.add(rax, 1).unwrap();
    a.mov(qword_ptr(data), rax).unwrap();
    a.mov(qword_ptr(ro), rax).unwrap(); // faults: read-only page in the same granule
    engine.write(code, &a.assemble(code).unwrap()).unwrap();
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.state_mut().rip = code;
    cpu.state_mut().gpr[reg::RSP] = stack + 0x1F00;
    match cpu.run() {
        Exit::Fault { fault: Fault::Access { addr, access: Access::Write }, .. } => assert_eq!(addr, ro),
        e => panic!("{e:?}"),
    }
    let mut b = [0u8; 8];
    engine.read(data, &mut b).unwrap();
    assert_eq!(u64::from_le_bytes(b), 6);
}

#[test]
fn unmap_and_remap_inside_a_shared_granule() {
    let g = 0x0C10_0000u64;
    let engine = Engine::new().unwrap();
    engine.map(g, 0x1000, Prot::RW).unwrap();
    engine.map(g + 0x1000, 0x2000, Prot::RW).unwrap();
    engine.write(g, &[0xAA; 8]).unwrap();
    engine.write(g + 0x1000, &[0xBB; 8]).unwrap();
    engine.unmap(g + 0x1000).unwrap();
    assert!(matches!(engine.read(g + 0x1000, &mut [0u8; 1]), Err(Error::NotMapped)));
    engine.map(g + 0x1000, 0x1000, Prot::RW).unwrap();
    let mut b = [0u8; 8];
    engine.read(g + 0x1000, &mut b).unwrap();
    assert_eq!(b, [0; 8], "remapped pages are zeroed");
    engine.read(g, &mut b).unwrap();
    assert_eq!(b, [0xAA; 8], "the neighbour is untouched");
}

#[test]
fn misaligned_overlapping_and_host_owned_ranges_fail() {
    let g = 0x0C20_0000u64;
    let engine = Engine::new().unwrap();
    assert!(matches!(engine.map(g + 0x10, 0x1000, Prot::RW), Err(Error::Misaligned)));
    assert!(matches!(engine.map(g, 0x800, Prot::RW), Err(Error::Misaligned)));
    engine.map(g, 0x2000, Prot::RW).unwrap();
    assert!(matches!(engine.map(g + 0x1000, 0x1000, Prot::RW), Err(Error::Occupied)));
    // A host reservation in a range the guest mapping touches.
    let host = g + 0x2_0000;
    host_reserve(host, 0x1_0000);
    assert!(matches!(engine.map(host + 0x1000, 0x1000, Prot::RW), Err(Error::Occupied)));
    // A guest range ending in the host reservation fails without leaking its own reservations.
    assert!(matches!(engine.map(g + 0x1_0000, 0x1_1000, Prot::RW), Err(Error::Occupied)));
    assert!(host_free(g + 0x1_0000));
    host_release(host, 0x1_0000);
}

#[test]
fn mappings_spanning_reservations_and_release() {
    let g = 0x0C30_0000u64;
    let engine = Engine::new().unwrap();
    engine.map(g, 0x1000, Prot::RW).unwrap(); // reserves granule g
    // Spans the rest of granule g (already reserved) and two new granules.
    let big = g + 0x1000;
    let size = 0x2_F000;
    engine.map(big, size, Prot::RW).unwrap();
    let data: Vec<u8> = (0..size as usize).map(|i| i as u8).collect();
    engine.write(big, &data).unwrap(); // write + protect across reservation boundaries
    engine.protect(big, Prot::R).unwrap();
    let mut back = vec![0u8; size as usize];
    engine.read(big, &mut back).unwrap();
    assert_eq!(back, data);
    engine.unmap(g).unwrap();
    #[cfg(windows)]
    assert!(!host_free(g), "Windows granule still holds pages of `big`");
    #[cfg(target_os = "linux")]
    assert!(host_free(g), "Linux releases the independent first page");
    engine.unmap(big).unwrap();
    for gr in [g, g + 0x1_0000, g + 0x2_0000] {
        assert!(host_free(gr), "reservation at {gr:#x} was not released");
    }
}
