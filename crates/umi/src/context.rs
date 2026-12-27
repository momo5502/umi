//! The per-vCPU context block. It lives below 2 GiB, so translated code reaches every field with an
//! absolute disp32 operand (context strategy C2, ARCHITECTURE §6). The layout is shared by the
//! generated stubs, the translator and the fault handler.

use crate::state::CpuState;
use core::mem::offset_of;

/// Spill slots used by rewritten sequences. The fault-recovery metadata names them by index.
pub const SPILL_RAX: usize = 0;
pub const SPILL_RCX: usize = 1;
pub const SPILL_RDX: usize = 2;
/// Scratch register of a segment-override rewrite (which register is recorded in `Meta::seg`).
pub const SPILL_SEG: usize = 4;
/// Guest flags (LAHF/SETO image) saved by a memory-watch guard or edge-coverage prologue.
pub const SPILL_FLAGS: usize = 5;
/// Extra temporary scratch slot (used by 32-bit address-size segment rewrites).
pub const SPILL_TMP: usize = 6;

/// Entries of the watched-page table (a power of two).
pub const WATCH_PAGES: usize = 4096;
/// A watched-page table entry that matches no page.
pub const WATCH_EMPTY: u64 = u64::MAX;
/// A watched-page table entry shared by several watched pages: every page that maps to it may hit.
pub const WATCH_COLLISION: u64 = u64::MAX - 1;

/// Room for the largest XSAVE area of current CPUs (AMX tile data alone is 8 KiB).
pub const XSAVE_CAPACITY: usize = 16384;
pub const MAX_CACHE_REGIONS: usize = 8;
pub const COVERAGE_SLAB_SIZE: usize = 1 << 20;
/// Size of the fixed AFL-style edge-coverage map (128 KiB).
pub const EDGE_MAP_SIZE: usize = 1 << 17;

#[repr(C, align(64))]
pub struct Context {
    pub state: CpuState,
    /// Host RSP saved by `enter`.
    pub host_rsp: u64,
    /// Exit reason written by cache code: `kind | site << 8`.
    pub reason: u64,
    /// Host address `enter` jumps to.
    pub host_target: u64,
    /// XSAVE requested-feature bitmap (XCR0 subset).
    pub xsave_mask: u64,
    /// Guest target of an IBL miss.
    pub ibl_target: u64,
    /// Host fault capture, written by the VEH.
    pub fault_host_pc: u64,
    pub fault_code: u64,
    pub fault_addr: u64,
    pub fault_access: u64,
    /// Code-cache ranges this context executes in ([lo, hi) pairs; `cache_count` used), and where
    /// the VEH redirects to.
    pub cache_ranges: [[u64; 2]; MAX_CACHE_REGIONS],
    pub cache_count: u64,
    pub exit_from_handler: u64,
    /// The exit stub's address: cache code far from the stubs leaves via `jmp [exit_ptr]`.
    pub exit_ptr: u64,
    /// Far pointer (offset32, selector16) used to enter compatibility mode.
    pub far_ptr: u64,
    /// Guest TEB stack bounds installed while guest code runs (0 = keep the host's), and the
    /// saved host values. Windows-host specific (S2c).
    pub guest_stack_bounds: [u64; 3],
    pub host_stack_bounds: [u64; 3],
    pub spill: [u64; 8],
    /// Nonzero: stop at the next block entry (written by `StopHandle` from any thread).
    pub stop: u64,
    /// Instruction budget left in the current chunk (low dword, signed; counted blocks only).
    pub remaining: u64,
    /// Previous hashed block location (shifted right by 1) for inline edge coverage.
    pub prev_loc: u64,
    pub xsave: Xsave,
    /// Nonzero: every data access may hit a memory watch (the watched ranges are too large for
    /// `watch_pages`).
    pub watch_all: u64,
    /// Watched guest pages, direct-mapped by page number: the page, `WATCH_EMPTY` or
    /// `WATCH_COLLISION`. A watched page is never missing (false positives only).
    pub watch_pages: [u64; WATCH_PAGES],
    /// FXSAVE scratch: cache code stores the full x87 state here right after a guest state save,
    /// so the FIP fixup sees the untruncated host FIP.
    pub fx_scratch: FxArea,
}

#[repr(C, align(64))]
pub struct Xsave(pub [u8; XSAVE_CAPACITY]);

#[repr(C, align(64))]
/// [0..512): FXSAVE image; [512..540): 28-byte FNSTENV image.
pub struct FxArea(pub [u8; 576]);

pub const OFF_GPR: u64 = offset_of!(Context, state) as u64 + offset_of!(CpuState, gpr) as u64;
pub const OFF_RFLAGS: u64 = offset_of!(Context, state) as u64 + offset_of!(CpuState, rflags) as u64;
pub const OFF_FS_BASE: u64 = offset_of!(Context, state) as u64 + offset_of!(CpuState, fs_base) as u64;
pub const OFF_GS_BASE: u64 = offset_of!(Context, state) as u64 + offset_of!(CpuState, gs_base) as u64;
pub const OFF_HOST_RSP: u64 = offset_of!(Context, host_rsp) as u64;
pub const OFF_REASON: u64 = offset_of!(Context, reason) as u64;
pub const OFF_HOST_TARGET: u64 = offset_of!(Context, host_target) as u64;
pub const OFF_XSAVE_MASK: u64 = offset_of!(Context, xsave_mask) as u64;
pub const OFF_IBL_TARGET: u64 = offset_of!(Context, ibl_target) as u64;
pub const OFF_FAR_PTR: u64 = offset_of!(Context, far_ptr) as u64;
#[cfg(windows)]
pub const OFF_GUEST_STACK_BOUNDS: u64 = offset_of!(Context, guest_stack_bounds) as u64;
#[cfg(windows)]
pub const OFF_HOST_STACK_BOUNDS: u64 = offset_of!(Context, host_stack_bounds) as u64;
pub const OFF_SPILL: u64 = offset_of!(Context, spill) as u64;
pub const OFF_EXIT_PTR: u64 = offset_of!(Context, exit_ptr) as u64;
pub const OFF_STOP: u64 = offset_of!(Context, stop) as u64;
pub const OFF_REMAINING: u64 = offset_of!(Context, remaining) as u64;
pub const OFF_PREV_LOC: u64 = offset_of!(Context, prev_loc) as u64;
pub const OFF_XSAVE: u64 = offset_of!(Context, xsave) as u64;
pub const OFF_FX_SCRATCH: u64 = offset_of!(Context, fx_scratch) as u64;
pub const OFF_WATCH_ALL: u64 = offset_of!(Context, watch_all) as u64;
pub const OFF_WATCH_PAGES: u64 = offset_of!(Context, watch_pages) as u64;

const _: () = assert!(OFF_XSAVE.is_multiple_of(64));

/// Exit reason kinds (low byte of `Context::reason`).
pub mod reason {
    /// A direct-branch site whose target is not translated or linked yet.
    pub const LINK: u64 = 1;
    /// An indirect branch whose target is not in the IBL table.
    pub const IBL_MISS: u64 = 2;
    /// A site that exits to the embedder (syscall, int, unsupported, ...).
    pub const SITE: u64 = 3;
    /// A host exception captured by the VEH.
    pub const FAULT: u64 = 4;
}

impl Context {
    pub fn spill_addr(base: u64, slot: usize) -> u64 {
        base + OFF_SPILL + slot as u64 * 8
    }
}
