//! Host CPU / OS capability probe (PLAN S0).
//!
//! CPUID tells us what the silicon supports; the OS decides what is actually usable in user mode
//! (XCR0 for extended state, OS-reported FSGSBASE). Strategy decisions must use the OS view.

use core::arch::x86_64::{__cpuid, __cpuid_count};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HostCaps {
    /// Vendor string from CPUID leaf 0.
    pub vendor: [u8; 12],
    /// CPUID reports the FSGSBASE instructions (CPUID.7.0:EBX[0]).
    pub cpu_fsgsbase: bool,
    /// The OS allows user-mode rd/wr{fs,gs}base (Windows: PF_RDWRFSGSBASE_AVAILABLE).
    pub os_fsgsbase: bool,
    /// The OS enabled XSAVE (CPUID.1:ECX.OSXSAVE).
    pub osxsave: bool,
    /// XCR0: the state components the OS saves and restores.
    pub xcr0: u64,
    /// XSAVE area size for the components enabled in XCR0 (CPUID.D.0:EBX).
    pub xsave_size: u32,
    /// CPUID.D.1:EAX bits.
    pub xsaveopt: bool,
    pub xsavec: bool,
    pub avx: bool,
    /// Raw CPUID bits; use the `*_usable()` helpers for OS-enabled state.
    pub avx2: bool,
    pub avx512f: bool,
    /// The user-mode CET shadow stack is enforced for this process. `None` = query failed/unknown;
    /// callers that depend on it must treat unknown as unsafe.
    pub user_shadow_stack: Option<bool>,
}

impl HostCaps {
    pub fn vendor_str(&self) -> &str {
        core::str::from_utf8(&self.vendor).unwrap_or("?")
    }

    /// AVX is usable only if the CPU has it and the OS saves YMM state (XCR0 bits 1|2).
    pub fn avx_usable(&self) -> bool {
        self.avx && self.osxsave && (self.xcr0 & 0b110) == 0b110
    }

    pub fn avx2_usable(&self) -> bool {
        self.avx2 && self.avx_usable()
    }

    /// AVX-512 additionally needs opmask/ZMM_Hi256/Hi16_ZMM (XCR0 bits 5..7).
    pub fn avx512_usable(&self) -> bool {
        self.avx512f && self.avx_usable() && (self.xcr0 & 0xE0) == 0xE0
    }
}

fn xgetbv0() -> u64 {
    let (lo, hi): (u32, u32);
    // SAFETY: only executed when CPUID.OSXSAVE is set (checked by the caller).
    unsafe {
        core::arch::asm!("xgetbv", in("ecx") 0u32, out("eax") lo, out("edx") hi, options(nomem, nostack, preserves_flags));
    }
    (u64::from(hi) << 32) | u64::from(lo)
}

pub fn detect() -> HostCaps {
    let mut caps = HostCaps::default();

    let leaf0 = __cpuid(0);
    let max_leaf = leaf0.eax;
    caps.vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    caps.vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    caps.vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());

    let leaf1 = __cpuid(1);
    caps.osxsave = leaf1.ecx & (1 << 27) != 0;
    caps.avx = leaf1.ecx & (1 << 28) != 0;

    if max_leaf >= 7 {
        let leaf7 = __cpuid_count(7, 0);
        caps.cpu_fsgsbase = leaf7.ebx & 1 != 0;
        caps.avx2 = leaf7.ebx & (1 << 5) != 0;
        caps.avx512f = leaf7.ebx & (1 << 16) != 0;
    }

    if caps.osxsave {
        caps.xcr0 = xgetbv0();
        if max_leaf >= 0xD {
            caps.xsave_size = __cpuid_count(0xD, 0).ebx;
            let d1 = __cpuid_count(0xD, 1).eax;
            caps.xsaveopt = d1 & 1 != 0;
            caps.xsavec = d1 & 2 != 0;
        }
    }

    super::os::fill_os_caps(&mut caps);
    caps
}
