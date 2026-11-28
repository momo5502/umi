//! S6: identity-memory ownership with VirtualAlloc2 placeholders (ARCHITECTURE §7).
//!
//!  1. A fixed-address placeholder reservation succeeds, and an overlapping one fails atomically.
//!  2. Split a sub-range out of the placeholder and replace it with committed RW memory.
//!  3. A decommit keeps the claim: a foreign VirtualAlloc at that address fails.
//!  4. Release back to a placeholder (MEM_PRESERVE_PLACEHOLDER) keeps the claim; re-commit works.
//!  5. Low-4 GiB pool: the largest placeholder obtainable below 4 GiB, plus the free/occupied map.

use windows_sys::Win32::System::Memory::*;
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const MEM_COALESCE_PLACEHOLDERS: u32 = 0x1;
const MEM_PRESERVE_PLACEHOLDER_FREE: u32 = 0x2;

fn report(name: &str, pass: bool, detail: String) -> bool {
    println!("  {name:<44} {}  {detail}", if pass { "PASS" } else { "FAIL" });
    pass
}

unsafe fn placeholder(addr: u64, size: usize) -> u64 {
    VirtualAlloc2(GetCurrentProcess(), addr as *const _, size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, core::ptr::null_mut(), 0) as u64
}

unsafe fn placeholder_below(limit: u64, size: usize) -> u64 {
    let mut req = MEM_ADDRESS_REQUIREMENTS {
        LowestStartingAddress: core::ptr::null_mut(),
        HighestEndingAddress: (limit - 1) as *mut _,
        Alignment: 0,
    };
    let mut p = MEM_EXTENDED_PARAMETER::default();
    p.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
    p.Anonymous2.Pointer = (&mut req as *mut MEM_ADDRESS_REQUIREMENTS).cast();
    VirtualAlloc2(GetCurrentProcess(), core::ptr::null(), size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, PAGE_NOACCESS, &mut p, 1) as u64
}

unsafe fn replace_commit(addr: u64, size: usize) -> u64 {
    VirtualAlloc2(
        GetCurrentProcess(),
        addr as *const _,
        size,
        MEM_RESERVE | MEM_COMMIT | MEM_REPLACE_PLACEHOLDER,
        PAGE_READWRITE,
        core::ptr::null_mut(),
        0,
    ) as u64
}

unsafe fn split(addr: u64, size: usize) -> bool {
    VirtualFree(addr as *mut _, size, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER_FREE) != 0
}

unsafe fn region(addr: u64) -> MEMORY_BASIC_INFORMATION {
    let mut mbi: MEMORY_BASIC_INFORMATION = core::mem::zeroed();
    VirtualQuery(addr as *const _, &mut mbi, core::mem::size_of_val(&mbi));
    mbi
}

pub fn run() -> bool {
    let mut ok = true;
    unsafe {
        // 1. A fixed placeholder, then a colliding reservation.
        const SZ: usize = 16 << 20;
        let base = placeholder_below(1 << 32, SZ);
        ok &= report("1a) placeholder below 4 GiB", base != 0 && base + SZ as u64 <= 1 << 32, format!("{base:#x}"));
        let again = placeholder(base + 0x10_0000, 0x10_0000);
        let foreign = VirtualAlloc(base as *const _, 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as u64;
        ok &= report("1b) overlapping reservations fail", again == 0 && foreign == 0, format!("placeholder={again:#x} VirtualAlloc={foreign:#x}"));

        // 2. Split [base+1M, base+2M) out and commit it.
        let sub = base + 0x10_0000;
        let s1 = split(sub, 0x10_0000);
        let c = replace_commit(sub, 0x10_0000);
        let rw = c == sub && {
            *(sub as *mut u64) = 0x5151;
            *(sub as *const u64) == 0x5151
        };
        ok &= report("2) split + replace with committed RW", s1 && rw, format!("split={s1} commit={c:#x}"));

        // 3. Decommit: still reserved by us, and foreign allocations fail.
        let d = VirtualFree(sub as *mut _, 0x1000, MEM_DECOMMIT) != 0;
        let st = region(sub).State;
        let foreign = VirtualAlloc(sub as *const _, 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as u64;
        ok &= report("3) decommit keeps claim", d && st == MEM_RESERVE && foreign == 0, format!("state={st:#x} foreign={foreign:#x}"));

        // 4. Release back to a placeholder, then re-commit.
        let r = VirtualFree(sub as *mut _, 0x10_0000, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER_FREE) != 0;
        let foreign = VirtualAlloc(sub as *const _, 0x1000, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) as u64;
        let c2 = replace_commit(sub, 0x10_0000);
        ok &= report(
            "4) release-to-placeholder keeps claim",
            r && foreign == 0 && c2 == sub,
            format!("released={r} foreign={foreign:#x} recommit={c2:#x}"),
        );
        // Cleanup: turn the committed sub-range back into a placeholder, coalesce all three
        // placeholders into one, then release it. Checked so a leak can't skew the map in step 5.
        let back = VirtualFree(sub as *mut _, 0x10_0000, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER_FREE) != 0;
        let merged = VirtualFree(base as *mut _, SZ, MEM_RELEASE | MEM_COALESCE_PLACEHOLDERS) != 0;
        let freed = VirtualFree(base as *mut _, 0, MEM_RELEASE) != 0;
        let gone = region(base).State == MEM_FREE && region(base + SZ as u64 - 0x1000).State == MEM_FREE;
        ok &= report("4b) cleanup releases the whole claim", back && merged && freed && gone, format!("to-placeholder={back} coalesce={merged} release={freed} free={gone}"));

        // 5. Low-4 GiB map and the largest placeholder below 4 GiB.
        let mut addr = 0x1_0000u64;
        let (mut free, mut busy, mut largest) = (0u64, 0u64, 0u64);
        let mut busy_regions = Vec::new();
        while addr < 1 << 32 {
            let m = region(addr);
            let size = m.RegionSize as u64;
            if size == 0 {
                break;
            }
            if m.State == MEM_FREE {
                free += size.min((1 << 32) - addr);
                largest = largest.max(size.min((1 << 32) - addr));
            } else {
                busy += size;
                if m.State == MEM_COMMIT || m.State == MEM_RESERVE {
                    busy_regions.push((addr, size, m.Type));
                }
            }
            addr += size;
        }
        let mut biggest = 0u64;
        let mut size = largest & !0xFFFF;
        while size >= 0x10_0000 {
            let p = placeholder_below(1 << 32, size as usize);
            if p != 0 {
                biggest = size;
                VirtualFree(p as *mut _, 0, MEM_RELEASE);
                break;
            }
            size -= 0x100_0000.min(size);
        }
        ok &= report(
            "5) low-4GiB pool",
            biggest >= 1 << 30,
            format!(
                "free={} MiB occupied={} MiB largest free run={} MiB reservable={} MiB",
                free >> 20,
                busy >> 20,
                largest >> 20,
                biggest >> 20
            ),
        );
        for (a, s, t) in busy_regions.iter().take(12) {
            let kind = match *t {
                MEM_IMAGE => "image",
                MEM_MAPPED => "mapped",
                _ => "private",
            };
            println!("      occupied {a:#011x} +{:#x} {kind}", s);
        }
        if busy_regions.len() > 12 {
            println!("      ... {} more", busy_regions.len() - 12);
        }
    }
    ok
}
