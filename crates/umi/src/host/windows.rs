//! Windows host glue.

use super::caps::HostCaps;
use windows_sys::Win32::System::SystemServices::PROCESS_MITIGATION_USER_SHADOW_STACK_POLICY;
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetProcessMitigationPolicy, IsProcessorFeaturePresent, ProcessUserShadowStackPolicy,
};

/// Not in every SDK header version; value from winnt.h.
const PF_RDWRFSGSBASE_AVAILABLE: u32 = 22;

pub(super) fn fill_os_caps(caps: &mut HostCaps) {
    // SAFETY: plain Win32 queries with valid arguments.
    unsafe {
        caps.os_fsgsbase = IsProcessorFeaturePresent(PF_RDWRFSGSBASE_AVAILABLE) != 0;

        let mut policy: PROCESS_MITIGATION_USER_SHADOW_STACK_POLICY = core::mem::zeroed();
        if GetProcessMitigationPolicy(
            GetCurrentProcess(),
            ProcessUserShadowStackPolicy,
            (&mut policy as *mut PROCESS_MITIGATION_USER_SHADOW_STACK_POLICY).cast(),
            core::mem::size_of_val(&policy),
        ) != 0
        {
            // Bit 0 of the flags union: EnableUserShadowStack.
            caps.user_shadow_stack = Some(policy.Anonymous.Flags & 1 != 0);
        }
    }
}
