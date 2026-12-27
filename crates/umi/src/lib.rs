//! Umi: a same-ISA x86/x86-64 dynamic binary translator. See docs/ARCHITECTURE.md.
//!
//! ```no_run
//! use umi::{Engine, Exit, Prot, Vcpu};
//! let engine = Engine::new().unwrap();
//! engine.map(0x40_0000, 0x1000, Prot::RX).unwrap();
//! engine.write(0x40_0000, &[0x48, 0xC7, 0xC0, 0x2A, 0, 0, 0, 0x0F, 0x05]).unwrap(); // mov rax,42; syscall
//! let mut cpu = Vcpu::new(&engine).unwrap();
//! cpu.state_mut().rip = 0x40_0000;
//! assert!(matches!(cpu.run(), Exit::Syscall { .. }));
//! assert_eq!(cpu.state().gpr[umi::reg::RAX], 42);
//! ```

#[cfg(not(target_arch = "x86_64"))]
compile_error!("Umi requires an x86-64 host");

pub mod host;

mod context;
mod engine;
mod state;
mod stubs;
mod translate;

pub use engine::{Engine, Error, HookId, Stats, StopHandle, Vcpu};
pub use state::{reg, Access, CoverageMode, CpuState, Exit, Fault, MemAccess, MemEvent, Mode, Prot, Seg, TrapInsn};
