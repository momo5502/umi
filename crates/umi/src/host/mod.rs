//! Platform layer. Everything OS-specific lives below this module; the rest of the crate must not
//! depend on a particular host OS.

pub mod caps;

#[cfg(windows)]
#[path = "windows.rs"]
mod os;

#[cfg(windows)]
pub mod memory;

#[cfg(windows)]
pub mod space;

#[cfg(windows)]
pub mod veh;

#[cfg(not(windows))]
compile_error!("Umi currently supports only Windows x86-64 hosts (Linux is planned, see PLAN.md P3)");

pub use caps::{detect, HostCaps};

/// x64 TEB offsets of NtTib.StackBase, NtTib.StackLimit and DeallocationStack (S2c).
#[cfg(windows)]
pub const TEB_STACK_FIELDS: [u64; 3] = [0x08, 0x10, 0x1478];
