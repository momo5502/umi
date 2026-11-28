//! Platform layer. Everything OS-specific lives below this module; the rest of the crate must not
//! depend on a particular host OS.

pub mod caps;

#[cfg(windows)]
#[path = "windows.rs"]
mod os;

#[cfg(not(windows))]
compile_error!("Umi currently supports only Windows x86-64 hosts (Linux is planned, see PLAN.md P3)");

pub use caps::{detect, HostCaps};
