//! C ABI for Umi. The header is `include/umi.h`; `include/umi.hpp` wraps it for C++.
//!
//! Conventions: functions return `umi_status` (0 = OK). Handles are opaque pointers owned by the
//! caller and released with the matching `*_free`. A `umi_vcpu` must only be used from one thread at
//! a time; `umi_stop` may be called from any thread.

#![allow(non_camel_case_types, clippy::missing_safety_doc)]

use std::sync::Arc;
use umi::{Access, Engine, Error, Exit, Fault, Mode, Prot, StopHandle, TrapInsn, Vcpu};

pub type umi_status = i32;
pub const UMI_OK: umi_status = 0;
pub const UMI_ERR_OCCUPIED: umi_status = 1;
pub const UMI_ERR_NOT_MAPPED: umi_status = 2;
pub const UMI_ERR_HOST: umi_status = 3;
pub const UMI_ERR_UNSUPPORTED_HOST: umi_status = 4;
pub const UMI_ERR_INVALID_ARGUMENT: umi_status = 5;

pub struct umi_engine(Arc<Engine>);
pub struct umi_vcpu(Vcpu);
pub struct umi_stop_handle(StopHandle);

fn status(r: Result<(), Error>) -> umi_status {
    match r {
        Ok(()) => UMI_OK,
        Err(Error::Occupied) => UMI_ERR_OCCUPIED,
        Err(Error::NotMapped) => UMI_ERR_NOT_MAPPED,
        Err(Error::Host(_)) => UMI_ERR_HOST,
        Err(Error::UnsupportedHost(_)) => UMI_ERR_UNSUPPORTED_HOST,
    }
}

fn prot(p: u32) -> Prot {
    Prot(p as u8 & 7)
}

// ---- engine ----

#[no_mangle]
pub unsafe extern "C" fn umi_engine_new(out: *mut *mut umi_engine) -> umi_status {
    if out.is_null() {
        return UMI_ERR_INVALID_ARGUMENT;
    }
    match Engine::new() {
        Ok(e) => {
            *out = Box::into_raw(Box::new(umi_engine(e)));
            UMI_OK
        }
        Err(e) => status(Err(e)),
    }
}

/// Releases the handle. Guest memory is unmapped once no vCPU uses the engine any more.
#[no_mangle]
pub unsafe extern "C" fn umi_engine_free(e: *mut umi_engine) {
    if !e.is_null() {
        drop(Box::from_raw(e));
    }
}

#[no_mangle]
pub unsafe extern "C" fn umi_engine_map(e: *mut umi_engine, addr: u64, size: u64, prot_bits: u32) -> umi_status {
    if !addr.is_multiple_of(0x1000) || !size.is_multiple_of(0x1000) || size == 0 {
        return UMI_ERR_INVALID_ARGUMENT;
    }
    status((*e).0.map(addr, size, prot(prot_bits)))
}

#[no_mangle]
pub unsafe extern "C" fn umi_engine_protect(e: *mut umi_engine, addr: u64, prot_bits: u32) -> umi_status {
    status((*e).0.protect(addr, prot(prot_bits)))
}

#[no_mangle]
pub unsafe extern "C" fn umi_engine_unmap(e: *mut umi_engine, addr: u64) -> umi_status {
    status((*e).0.unmap(addr))
}

#[no_mangle]
pub unsafe extern "C" fn umi_engine_write(e: *mut umi_engine, addr: u64, data: *const u8, len: usize) -> umi_status {
    status((*e).0.write(addr, core::slice::from_raw_parts(data, len)))
}

#[no_mangle]
pub unsafe extern "C" fn umi_engine_read(e: *mut umi_engine, addr: u64, out: *mut u8, len: usize) -> umi_status {
    status((*e).0.read(addr, core::slice::from_raw_parts_mut(out, len)))
}

#[no_mangle]
pub unsafe extern "C" fn umi_engine_set_host_code(e: *mut umi_engine, on: bool) {
    (*e).0.set_host_code(on);
}

// ---- vcpu ----

#[repr(C)]
pub struct umi_cpu_state {
    pub gpr: [u64; 16],
    pub rip: u64,
    pub rflags: u64,
    pub fs_base: u64,
    pub gs_base: u64,
}

const _: () = assert!(core::mem::size_of::<umi_cpu_state>() == core::mem::size_of::<umi::CpuState>());

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_new(e: *mut umi_engine, out: *mut *mut umi_vcpu) -> umi_status {
    if out.is_null() || e.is_null() {
        return UMI_ERR_INVALID_ARGUMENT;
    }
    match Vcpu::new(&(*e).0) {
        Ok(v) => {
            *out = Box::into_raw(Box::new(umi_vcpu(v)));
            UMI_OK
        }
        Err(err) => status(Err(err)),
    }
}

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_free(v: *mut umi_vcpu) {
    if !v.is_null() {
        drop(Box::from_raw(v));
    }
}

/// The live architectural state. Valid until the vCPU is freed; don't touch it during `umi_vcpu_run`.
#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_state(v: *mut umi_vcpu) -> *mut umi_cpu_state {
    ((*v).0.state_mut() as *mut umi::CpuState).cast()
}

pub const UMI_MODE_X64: u32 = 0;
pub const UMI_MODE_X86: u32 = 1;

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_mode(v: *mut umi_vcpu) -> u32 {
    match (*v).0.mode() {
        Mode::X64 => UMI_MODE_X64,
        Mode::X86 => UMI_MODE_X86,
    }
}

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_set_mode(v: *mut umi_vcpu, mode: u32) {
    (*v).0.set_mode(if mode == UMI_MODE_X86 { Mode::X86 } else { Mode::X64 });
}

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_set_code_selectors(v: *mut umi_vcpu, x86: u16, x64: u16) {
    (*v).0.set_code_selectors(x86, x64);
}

/// The guest XSAVE image (standard format); `*size` receives its length.
#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_xsave_area(v: *mut umi_vcpu, size: *mut usize) -> *mut u8 {
    let a = (*v).0.xsave_area();
    if !size.is_null() {
        *size = a.len();
    }
    a.as_mut_ptr()
}

/// `base == 0` keeps the host's stack bounds.
#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_set_guest_stack(v: *mut umi_vcpu, base: u64, limit: u64, reserve: u64) {
    (*v).0.set_guest_stack((base != 0).then_some((base, limit, reserve)));
}

/// `budget == UINT64_MAX` means unlimited.
#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_set_budget(v: *mut umi_vcpu, budget: u64) {
    (*v).0.set_budget((budget != u64::MAX).then_some(budget));
}

/// Remaining budget, or UINT64_MAX if unlimited.
#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_budget_left(v: *mut umi_vcpu) -> u64 {
    (*v).0.budget_left().unwrap_or(u64::MAX)
}

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_set_stoppable(v: *mut umi_vcpu, on: bool) {
    (*v).0.set_stoppable(on);
}

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_stop_handle(v: *mut umi_vcpu) -> *mut umi_stop_handle {
    Box::into_raw(Box::new(umi_stop_handle((*v).0.stop_handle())))
}

/// Thread-safe.
#[no_mangle]
pub unsafe extern "C" fn umi_stop(h: *const umi_stop_handle) {
    (*h).0.stop();
}

#[no_mangle]
pub unsafe extern "C" fn umi_stop_handle_free(h: *mut umi_stop_handle) {
    if !h.is_null() {
        drop(Box::from_raw(h));
    }
}

/// Returns a nonzero hook id.
#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_add_exec_hook(v: *mut umi_vcpu, start: u64, end: u64) -> u64 {
    (*v).0.add_exec_hook(start, end).to_raw()
}

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_remove_exec_hook(v: *mut umi_vcpu, id: u64) {
    (*v).0.remove_exec_hook(umi::HookId::from_raw(id));
}

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_set_global_exec_hook(v: *mut umi_vcpu, on: bool) {
    (*v).0.set_global_exec_hook(on);
}

pub const UMI_TRAP_CPUID: u32 = 0;
pub const UMI_TRAP_RDTSC: u32 = 1;
pub const UMI_TRAP_RDTSCP: u32 = 2;
pub const UMI_TRAP_XGETBV: u32 = 3;

fn trap_insn(t: u32) -> Option<TrapInsn> {
    Some(match t {
        UMI_TRAP_CPUID => TrapInsn::Cpuid,
        UMI_TRAP_RDTSC => TrapInsn::Rdtsc,
        UMI_TRAP_RDTSCP => TrapInsn::Rdtscp,
        UMI_TRAP_XGETBV => TrapInsn::Xgetbv,
        _ => return None,
    })
}

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_set_trap(v: *mut umi_vcpu, insn: u32, on: bool) -> umi_status {
    match trap_insn(insn) {
        Some(t) => {
            (*v).0.set_trap(t, on);
            UMI_OK
        }
        None => UMI_ERR_INVALID_ARGUMENT,
    }
}

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_flush(v: *mut umi_vcpu) {
    (*v).0.flush();
}

// ---- exits ----

pub const UMI_EXIT_SYSCALL: u32 = 1;
pub const UMI_EXIT_INTERRUPT: u32 = 2;
pub const UMI_EXIT_FAULT: u32 = 3;
pub const UMI_EXIT_UNSUPPORTED: u32 = 4;
pub const UMI_EXIT_HOOK: u32 = 5;
pub const UMI_EXIT_TRAP: u32 = 6;
pub const UMI_EXIT_BUDGET_EXHAUSTED: u32 = 7;
pub const UMI_EXIT_STOPPED: u32 = 8;

pub const UMI_FAULT_ACCESS: u32 = 1;
pub const UMI_FAULT_DIVIDE_ERROR: u32 = 2;
pub const UMI_FAULT_OVERFLOW: u32 = 3;
pub const UMI_FAULT_INVALID_OPCODE: u32 = 4;
pub const UMI_FAULT_PRIVILEGED: u32 = 5;
pub const UMI_FAULT_GENERAL_PROTECTION: u32 = 6;
pub const UMI_FAULT_X87: u32 = 7;
pub const UMI_FAULT_SIMD: u32 = 8;
pub const UMI_FAULT_ALIGNMENT: u32 = 9;
pub const UMI_FAULT_OTHER: u32 = 10;

pub const UMI_ACCESS_READ: u32 = 1;
pub const UMI_ACCESS_WRITE: u32 = 2;
pub const UMI_ACCESS_EXECUTE: u32 = 4;

/// Why `umi_vcpu_run` returned. Fields not meaningful for `kind` are zero.
#[repr(C)]
pub struct umi_exit {
    pub kind: u32,
    /// Interrupt vector, fault kind (UMI_FAULT_*), or trap instruction (UMI_TRAP_*).
    pub detail: u32,
    /// Guest instruction the exit is about.
    pub pc: u64,
    /// Next instruction (syscall, interrupt, trap).
    pub next: u64,
    /// Faulting address (access faults) or host exception code (UMI_FAULT_OTHER).
    pub fault_addr: u64,
    /// UMI_ACCESS_* for access faults.
    pub access: u32,
    /// NUL-terminated static string for UMI_EXIT_UNSUPPORTED, else NULL.
    pub reason: *const core::ffi::c_char,
}

fn reason_cstr(r: &'static str) -> *const core::ffi::c_char {
    use std::collections::HashMap;
    use std::sync::Mutex;
    // Unsupported reasons are a small set of static strings; intern a NUL-terminated copy of each.
    static CACHE: Mutex<Option<HashMap<&'static str, &'static std::ffi::CStr>>> = Mutex::new(None);
    let mut c = CACHE.lock().unwrap();
    let map = c.get_or_insert_with(HashMap::new);
    map.entry(r).or_insert_with(|| Box::leak(std::ffi::CString::new(r).unwrap().into_boxed_c_str())).as_ptr()
}

#[no_mangle]
pub unsafe extern "C" fn umi_vcpu_run(v: *mut umi_vcpu, out: *mut umi_exit) -> umi_status {
    if v.is_null() || out.is_null() {
        return UMI_ERR_INVALID_ARGUMENT;
    }
    let exit = (*v).0.run();
    let mut e = umi_exit { kind: 0, detail: 0, pc: 0, next: 0, fault_addr: 0, access: 0, reason: core::ptr::null() };
    match exit {
        Exit::Syscall { pc, next } => (e.kind, e.pc, e.next) = (UMI_EXIT_SYSCALL, pc, next),
        Exit::Interrupt { vector, pc, next } => (e.kind, e.detail, e.pc, e.next) = (UMI_EXIT_INTERRUPT, vector.into(), pc, next),
        Exit::Fault { pc, fault } => {
            e.kind = UMI_EXIT_FAULT;
            e.pc = pc;
            e.detail = match fault {
                Fault::Access { addr, access } => {
                    e.fault_addr = addr;
                    e.access = match access {
                        Access::Read => UMI_ACCESS_READ,
                        Access::Write => UMI_ACCESS_WRITE,
                        Access::Execute => UMI_ACCESS_EXECUTE,
                    };
                    UMI_FAULT_ACCESS
                }
                Fault::DivideError => UMI_FAULT_DIVIDE_ERROR,
                Fault::Overflow => UMI_FAULT_OVERFLOW,
                Fault::InvalidOpcode => UMI_FAULT_INVALID_OPCODE,
                Fault::Privileged => UMI_FAULT_PRIVILEGED,
                Fault::GeneralProtection => UMI_FAULT_GENERAL_PROTECTION,
                Fault::X87 => UMI_FAULT_X87,
                Fault::Simd => UMI_FAULT_SIMD,
                Fault::Alignment => UMI_FAULT_ALIGNMENT,
                Fault::Other(code) => {
                    e.fault_addr = code.into();
                    UMI_FAULT_OTHER
                }
            };
        }
        Exit::Unsupported { pc, reason } => (e.kind, e.pc, e.reason) = (UMI_EXIT_UNSUPPORTED, pc, reason_cstr(reason)),
        Exit::Hook { pc } => (e.kind, e.pc) = (UMI_EXIT_HOOK, pc),
        Exit::Trap { insn, pc, next } => {
            e.kind = UMI_EXIT_TRAP;
            e.detail = match insn {
                TrapInsn::Cpuid => UMI_TRAP_CPUID,
                TrapInsn::Rdtsc => UMI_TRAP_RDTSC,
                TrapInsn::Rdtscp => UMI_TRAP_RDTSCP,
                TrapInsn::Xgetbv => UMI_TRAP_XGETBV,
            };
            (e.pc, e.next) = (pc, next);
        }
        Exit::BudgetExhausted => e.kind = UMI_EXIT_BUDGET_EXHAUSTED,
        Exit::Stopped => e.kind = UMI_EXIT_STOPPED,
    }
    *out = e;
    UMI_OK
}
