//! Platform layer. Everything OS-specific lives below this module; the rest of the crate must not
//! depend on a particular host OS.

pub mod caps;

#[cfg(windows)]
#[path = "windows.rs"]
mod os;

#[cfg(target_os = "linux")]
#[path = "linux.rs"]
mod os;

#[cfg(windows)]
pub mod memory;
#[cfg(target_os = "linux")]
#[path = "linux_memory.rs"]
pub mod memory;

#[cfg(windows)]
pub mod space;
#[cfg(target_os = "linux")]
#[path = "linux_space.rs"]
pub mod space;

#[cfg(windows)]
pub mod veh;
#[cfg(target_os = "linux")]
#[path = "linux_signal.rs"]
pub mod veh;

pub mod thread;

#[cfg(not(any(windows, target_os = "linux")))]
compile_error!("Umi supports Windows and Linux x86-64 hosts");

pub use caps::{detect, HostCaps};

/// x64 TEB offsets of NtTib.StackBase, NtTib.StackLimit and DeallocationStack (S2c).
#[cfg(windows)]
pub const TEB_STACK_FIELDS: [u64; 3] = [0x08, 0x10, 0x1478];
