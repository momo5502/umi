//! Umi: a same-ISA x86/x86-64 dynamic binary translator. See docs/ARCHITECTURE.md.

#[cfg(not(target_arch = "x86_64"))]
compile_error!("Umi requires an x86-64 host");

pub mod host;
