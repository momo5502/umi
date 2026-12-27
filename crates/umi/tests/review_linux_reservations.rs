#![cfg(target_os = "linux")]

use umi::{Engine, Prot};

const PAGE: u64 = 0x1000;

struct ExternalMapping {
    base: u64,
    size: u64,
}

impl ExternalMapping {
    fn replace(base: u64, size: u64) -> Self {
        let got = unsafe {
            libc::mmap(base as *mut _, size as usize, libc::PROT_READ | libc::PROT_WRITE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED, -1, 0)
        };
        assert_eq!(got as u64, base);
        Self { base, size }
    }
}

impl Drop for ExternalMapping {
    fn drop(&mut self) {
        unsafe { libc::munmap(self.base as *mut _, self.size as usize) };
    }
}

fn is_free(base: u64, size: u64) -> bool {
    let got = unsafe { libc::mmap(base as *mut _, size as usize, libc::PROT_NONE, libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_FIXED_NOREPLACE, -1, 0) };
    if got == libc::MAP_FAILED {
        return false;
    }
    assert_eq!(unsafe { libc::munmap(got, size as usize) }, 0);
    got as u64 == base
}

#[test]
fn external_subrange_keeps_pinned_fragments_and_can_be_reclaimed_in_parts() {
    let engine = Engine::new().unwrap();
    let base = 0x2500_0000;
    let external = base + 2 * PAGE;
    let end = base + 7 * PAGE;
    engine.reserve(base, end - base).unwrap();
    let _mapping = ExternalMapping::replace(external, 2 * PAGE);
    engine.map_external(external, 2 * PAGE, Prot::RW).unwrap();
    assert_eq!(engine.owned_ranges(base, end), [(base, external), (external + 2 * PAGE, end)]);
    engine.write(external + PAGE, &[0x5a]).unwrap();

    engine.release(base, 2 * PAGE);
    assert!(is_free(base, 2 * PAGE));
    engine.map(end - PAGE, PAGE, Prot::RW).unwrap();
    engine.unmap(end - PAGE).unwrap();
    assert!(engine.owns(end - PAGE));

    engine.unmap(external).unwrap();
    assert_eq!(unsafe { libc::mprotect(external as *mut _, PAGE as usize, libc::PROT_NONE) }, 0);
    engine.reclaim(external, PAGE).unwrap();
    assert!(is_free(external, PAGE));
    assert_eq!(unsafe { *((external + PAGE) as *const u8) }, 0x5a);
    assert!(engine.owns(external + 2 * PAGE));

    assert_eq!(unsafe { libc::mprotect((external + PAGE) as *mut _, PAGE as usize, libc::PROT_NONE) }, 0);
    engine.reclaim(external + PAGE, PAGE).unwrap();
    assert!(is_free(external, 2 * PAGE));
    engine.release(external + 2 * PAGE, end - external - 2 * PAGE);
    assert!(is_free(external + 2 * PAGE, end - external - 2 * PAGE));
}

#[test]
fn external_subrange_preserves_mapped_fragments_until_their_last_page_is_unmapped() {
    let engine = Engine::new().unwrap();
    let base = 0x2510_0000;
    let external = base + 4 * PAGE;
    let end = base + 9 * PAGE;
    engine.reserve(base, end - base).unwrap();
    engine.map(base + PAGE, 2 * PAGE, Prot::RW).unwrap();
    engine.map(base + 6 * PAGE, 2 * PAGE, Prot::RW).unwrap();
    engine.write(base + 2 * PAGE, &[0x3c]).unwrap();
    engine.write(base + 7 * PAGE, &[0xa5]).unwrap();
    engine.release(base, end - base);
    let _mapping = ExternalMapping::replace(external, PAGE);
    engine.map_external(external, PAGE, Prot::RW).unwrap();
    assert_eq!(engine.owned_ranges(base, end), [(base, external), (external + PAGE, end)]);

    engine.unmap_range(base + PAGE, PAGE).unwrap();
    assert!(engine.owns(base));
    let mut byte = [0];
    engine.read(base + 2 * PAGE, &mut byte).unwrap();
    assert_eq!(byte, [0x3c]);
    engine.unmap_range(base + 2 * PAGE, PAGE).unwrap();
    assert!(!engine.owns(base));
    assert!(is_free(base, external - base));
    engine.read(base + 7 * PAGE, &mut byte).unwrap();
    assert_eq!(byte, [0xa5]);
    assert!(engine.owns(end - PAGE));

    engine.unmap_range(base + 6 * PAGE, PAGE).unwrap();
    assert!(engine.owns(end - PAGE));
    engine.unmap_range(base + 7 * PAGE, PAGE).unwrap();
    assert!(is_free(external + PAGE, end - external - PAGE));
    engine.write(external, &[0x69]).unwrap();
    engine.unmap(external).unwrap();
    drop(engine);
    assert_eq!(unsafe { *(external as *const u8) }, 0x69);
}

#[test]
fn takeover_releases_empty_unpinned_fragments_and_drop_releases_only_owned_pages() {
    let engine = Engine::new().unwrap();
    let base = 0x2520_0000;
    let external = base + PAGE;
    let end = base + 5 * PAGE;
    engine.reserve(base, end - base).unwrap();
    engine.map(base + 2 * PAGE, 2 * PAGE, Prot::RW).unwrap();
    engine.release(base, end - base);
    let _mapping = ExternalMapping::replace(external, PAGE);
    engine.map_external(external, PAGE, Prot::RW).unwrap();
    assert_eq!(engine.owned_ranges(base, end), [(external + PAGE, end)]);
    assert!(is_free(base, PAGE));
    engine.write(external, &[0xc3]).unwrap();
    engine.write(base + 3 * PAGE, &[0x7e]).unwrap();
    let mut byte = [0];
    engine.read(base + 3 * PAGE, &mut byte).unwrap();
    assert_eq!(byte, [0x7e]);

    drop(engine);
    assert!(is_free(external + PAGE, end - external - PAGE));
    assert_eq!(unsafe { *(external as *const u8) }, 0xc3);
}
