//! Guest-visible CPU state and the exit API.

/// Tiny local bitflags so the crate needs no extra dependency.
macro_rules! bitflags_lite {
    ($(#[$m:meta])* pub struct $name:ident: $t:ty { $(const $f:ident = $v:expr;)* }) => {
        $(#[$m])*
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name(pub $t);
        impl $name {
            $(pub const $f: $name = $name($v);)*
            pub fn contains(self, other: $name) -> bool { self.0 & other.0 == other.0 }
        }
        impl core::ops::BitOr for $name {
            type Output = $name;
            fn bitor(self, o: $name) -> $name { $name(self.0 | o.0) }
        }
    };
}


/// Guest execution mode, derived from the guest code segment. Part of every translation key: the
/// same guest PC decodes differently in each mode (ARCHITECTURE §4).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Mode {
    /// 64-bit long mode.
    X64,
    /// 32-bit protected or compatibility mode.
    X86,
}

impl Mode {
    pub fn bitness(self) -> u32 {
        match self {
            Mode::X64 => 64,
            Mode::X86 => 32,
        }
    }
}

/// General-purpose register indices, in hardware encoding order.
pub mod reg {
    pub const RAX: usize = 0;
    pub const RCX: usize = 1;
    pub const RDX: usize = 2;
    pub const RBX: usize = 3;
    pub const RSP: usize = 4;
    pub const RBP: usize = 5;
    pub const RSI: usize = 6;
    pub const RDI: usize = 7;
    pub const R8: usize = 8;
    pub const R9: usize = 9;
    pub const R10: usize = 10;
    pub const R11: usize = 11;
    pub const R12: usize = 12;
    pub const R13: usize = 13;
    pub const R14: usize = 14;
    pub const R15: usize = 15;
}

/// Architectural guest CPU state. Lives inside the vCPU's context block, which translated code
/// accesses directly.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CpuState {
    pub gpr: [u64; 16],
    pub rip: u64,
    pub rflags: u64,
    pub fs_base: u64,
    pub gs_base: u64,
    /// Guest-visible data segment selectors, indexed by `Seg` (CS comes from the mode and
    /// `Vcpu::set_code_selectors`). Reads (`mov r, sreg`, `push sreg`) see these values; loads
    /// update them (see `Exit::SegmentLoad`). Defaults are Windows x64's.
    pub sel: [u16; 6],
}

/// Segment registers, in hardware encoding order (index into `CpuState::sel`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Seg {
    Es = 0,
    Cs = 1,
    Ss = 2,
    Ds = 3,
    Fs = 4,
    Gs = 5,
}

impl Default for CpuState {
    fn default() -> Self {
        Self { gpr: [0; 16], rip: 0, rflags: 0x202, fs_base: 0, gs_base: 0, sel: [0x2B, 0x33, 0x2B, 0x2B, 0x53, 0x2B] }
    }
}

/// Kind of memory access that faulted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    Execute,
}

/// A synchronous guest exception the host CPU raised while running translated code (or that the
/// translator detected, e.g. an instruction fetch from non-executable memory).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fault {
    /// #PF-like: access to unmapped or protected memory.
    Access { addr: u64, access: Access },
    /// #DE
    DivideError,
    /// #OF from `into`
    Overflow,
    /// #UD: undefined or unsupported-by-host opcode.
    InvalidOpcode,
    /// #GP from a privileged instruction (`hlt`, `cli`, ...).
    Privileged,
    /// #GP for other reasons (e.g. a far transfer to an unknown code selector).
    GeneralProtection,
    /// x87 floating-point exception.
    X87,
    /// SIMD floating-point exception (#XM).
    Simd,
    /// Misaligned access with alignment checking enabled (#AC).
    Alignment,
    /// Any other host exception, by host exception code.
    Other(u32),
}

/// Why `Vcpu::run` returned. `pc` is always the guest address of the instruction concerned.
/// After the exit, `CpuState::rip` holds the architectural resume address: the next instruction
/// for traps (`syscall`, `int n`), and the faulting instruction itself for faults.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exit {
    /// `syscall` (x64) or `sysenter` (x86). RCX/R11 are written as the instruction does
    /// (`rcx = next`, `r11 = rflags`) for `syscall`.
    Syscall { pc: u64, next: u64 },
    /// `int n`, `int3` (vector 3), `int1` (vector 1).
    Interrupt { vector: u8, pc: u64, next: u64 },
    /// A fault; `rip == pc`, so re-running retries the instruction.
    Fault { pc: u64, fault: Fault },
    /// The translator cannot handle this instruction yet. State is as before the instruction.
    Unsupported { pc: u64, reason: &'static str },
    /// An execution hook fired before the instruction at `pc` (`rip == pc`). The next `run`
    /// executes that instruction without firing the hook again, unless `rip` was changed.
    Hook { pc: u64 },
    /// A trapped instruction (see `Vcpu::set_trap`). The embedder emulates it; `rip == next`.
    Trap { insn: TrapInsn, pc: u64, next: u64 },
    /// The instruction budget ran out exactly; `rip` is the next instruction to execute. With no
    /// budget left, nothing of the next instruction is observable (hook exits included).
    BudgetExhausted,
    /// A `StopHandle` requested a stop; `rip` is the next instruction to execute.
    Stopped,
    /// The guest loaded FS or GS (`mov fs, ax`, `pop gs`, ...). The selector is already stored
    /// in `CpuState::sel` and `rip == next`; the embedder sets `fs_base`/`gs_base` from its
    /// descriptor tables and resumes. (DS/ES/SS loads are flat and don't exit.)
    SegmentLoad { seg: Seg, selector: u16, pc: u64, next: u64 },
    /// Single-step trap (#DB): TF was set and the instruction at `pc` completed; `rip == next`
    /// (which is the branch target for a taken branch). TF stays set in `CpuState::rflags`; the
    /// embedder clears it to stop stepping.
    SingleStep { pc: u64, next: u64 },
    /// A basic-block hook (see `Vcpu::set_block_hook`) fired before the guest block at `pc`
    /// (`rip == pc`): the block spans `size` bytes and `insns` instructions. The next `run` executes
    /// that block without firing the hook again, unless `rip` was changed.
    Block { pc: u64, size: u32, insns: u32 },
    /// The instruction at `pc` completed and made data accesses that overlap watched ranges (see
    /// `Vcpu::set_memory_watch`); `Vcpu::memory_events` lists them. Registers and memory are as
    /// after the instruction, but `rip == pc`: the next `run` continues at `next`, unless `rip` was
    /// changed.
    Memory { pc: u64, next: u64 },
}

/// The kind of a watched data access.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MemAccess {
    Read,
    Write,
}

/// A watched data access of the instruction an `Exit::Memory` reports.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemEvent<'a> {
    pub kind: MemAccess,
    /// Where the access starts, and its whole architectural size.
    pub addr: u64,
    pub size: usize,
    /// The bytes read (as the instruction consumed them) or written (as committed).
    pub data: &'a [u8],
}

/// Instructions that can be trapped instead of executing natively.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TrapInsn {
    Cpuid,
    Rdtsc,
    Rdtscp,
    Xgetbv,
}

/// Inline execution-coverage instrumentation mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CoverageMode {
    /// Record each covered block PC in a per-block byte slot.
    #[default]
    Block,
    /// Record AFL-style `(prev_loc ^ cur_loc)` hit counts in a fixed 128 KiB edge map.
    Edge,
}

impl Exit {
    /// The guest instruction the exit is about, if any.
    pub fn pc(&self) -> Option<u64> {
        match *self {
            Exit::Syscall { pc, .. }
            | Exit::Interrupt { pc, .. }
            | Exit::Fault { pc, .. }
            | Exit::Unsupported { pc, .. }
            | Exit::Hook { pc }
            | Exit::Trap { pc, .. }
            | Exit::SegmentLoad { pc, .. }
            | Exit::SingleStep { pc, .. }
            | Exit::Block { pc, .. }
            | Exit::Memory { pc, .. } => Some(pc),
            Exit::BudgetExhausted | Exit::Stopped => None,
        }
    }
}

bitflags_lite! {
    /// Guest page protection.
    pub struct Prot: u8 {
        const R = 1;
        const W = 2;
        const X = 4;
    }
}

impl Prot {
    pub const NONE: Prot = Prot(0);
    pub const RW: Prot = Prot(3);
    pub const RX: Prot = Prot(5);
    pub const RWX: Prot = Prot(7);
}
