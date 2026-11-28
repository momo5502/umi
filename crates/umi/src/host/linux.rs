//! Linux host capability probes.

use super::caps::HostCaps;

const HWCAP2_FSGSBASE: libc::c_ulong = 1 << 1;
const ARCH_SHSTK_STATUS: libc::c_ulong = 0x5005;
const ARCH_SHSTK_SHSTK: libc::c_ulong = 1;

pub(super) fn fill_os_caps(caps: &mut HostCaps) {
    let hwcap2 = unsafe { libc::getauxval(libc::AT_HWCAP2) };
    caps.os_fsgsbase = caps.cpu_fsgsbase && hwcap2 & HWCAP2_FSGSBASE != 0;

    let mut features: libc::c_ulong = 0;
    let result = unsafe { libc::syscall(libc::SYS_arch_prctl, ARCH_SHSTK_STATUS, &mut features) };
    caps.user_shadow_stack = if result == 0 {
        Some(features & ARCH_SHSTK_SHSTK != 0)
    } else {
        match std::io::Error::last_os_error().raw_os_error() {
            Some(libc::EINVAL) => Some(false),
            _ => None,
        }
    };
}
