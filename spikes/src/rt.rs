//! Minimal runtime shared by the spikes: low-memory allocation, a vCPU context block, and
//! generated per-vCPU enter/exit stubs using context strategy C2 (absolute low-2GiB address,
//! ARCHITECTURE §6). Spike code, not the final engine.

use iced_x86::code_asm::*;
use iced_x86::BlockEncoderOptions;
use windows_sys::Win32::System::Memory::{VirtualAlloc, VirtualFree, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE};

pub const GPR_NAMES: [&str; 16] =
    ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];

/// Context block layout. Every field is reachable as an absolute disp32 address from cache code.
#[repr(C, align(64))]
pub struct Context {
    pub gpr: [u64; 16],    // 0x000
    pub rip: u64,          // 0x080
    pub rflags: u64,       // 0x088
    pub host_rsp: u64,     // 0x090
    pub reason: u64,       // 0x098
    pub fault_pc: u64,     // 0x0A0
    pub fault_addr: u64,   // 0x0A8
    pub xsave_mask: u64,   // 0x0B0
    pub scratch: [u64; 9], // 0x0B8..0x100
    pub xsave: [u8; XSAVE_CAPACITY], // 0x100, 64-byte aligned
}

pub const OFF_GPR: u64 = 0x000;
pub const OFF_RIP: u64 = 0x080;
pub const OFF_RFLAGS: u64 = 0x088;
pub const OFF_HOST_RSP: u64 = 0x090;
pub const OFF_REASON: u64 = 0x098;
pub const OFF_XSAVE_MASK: u64 = 0x0B0;
/// scratch[0]: m16:32 far pointer used by `enter32`.
pub const OFF_FAR: u64 = 0x0B8;
/// scratch[1..4]: guest StackBase / StackLimit / DeallocationStack installed into the host TEB while
/// guest code runs. scratch[4..7]: the host values saved by `enter`.
pub const OFF_GUEST_TEB_STACK: u64 = 0x0C0;
pub const OFF_HOST_TEB_STACK: u64 = 0x0D8;
/// x64 TEB offsets: NtTib.StackBase, NtTib.StackLimit, DeallocationStack. Windows-host specific.
pub const TEB_STACK_FIELDS: [u64; 3] = [0x08, 0x10, 0x1478];
pub const OFF_XSAVE: u64 = 0x100;
/// Room for the largest XSAVE area of current CPUs (AMX tile data alone is 8 KiB).
pub const XSAVE_CAPACITY: usize = 16384;

const _: () = assert!(core::mem::offset_of!(Context, rip) == OFF_RIP as usize);
const _: () = assert!(core::mem::offset_of!(Context, rflags) == OFF_RFLAGS as usize);
const _: () = assert!(core::mem::offset_of!(Context, host_rsp) == OFF_HOST_RSP as usize);
const _: () = assert!(core::mem::offset_of!(Context, reason) == OFF_REASON as usize);
const _: () = assert!(core::mem::offset_of!(Context, xsave_mask) == OFF_XSAVE_MASK as usize);
const _: () = assert!(core::mem::offset_of!(Context, scratch) == OFF_FAR as usize);
const _: () = assert!(core::mem::offset_of!(Context, xsave) == OFF_XSAVE as usize);

/// A committed RWX region below 2 GiB (reachable with absolute disp32 addresses).
pub struct LowMem {
    pub base: u64,
    pub size: usize,
    used: usize,
}

impl LowMem {
    pub fn new(size: usize) -> Self {
        let mut addr: u64 = 0x1000_0000;
        while addr + size as u64 <= 0x7FFF_0000 {
            // SAFETY: fixed-address reservation; returns null if anything is already mapped there.
            let p = unsafe { VirtualAlloc(addr as *const _, size, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) };
            if !p.is_null() {
                return Self { base: p as u64, size, used: 0 };
            }
            addr += 0x0100_0000;
        }
        panic!("no free low-2GiB range of {size:#x} bytes");
    }

    pub fn alloc(&mut self, size: usize, align: usize) -> u64 {
        let start = (self.used + align - 1) & !(align - 1);
        assert!(start + size <= self.size, "LowMem exhausted");
        self.used = start + size;
        self.base + start as u64
    }

    /// Assemble `a` at a fresh location, copy it there, and return the address plus the final
    /// addresses of `labels`.
    pub fn emit_labels(&mut self, a: &mut CodeAssembler, labels: &[CodeLabel]) -> (u64, Vec<u64>) {
        let opt = BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS;
        // Assemble once to learn the size, then again at the final address.
        let probe = a.assemble_options(0x1000_0000, opt).expect("assemble");
        let addr = self.alloc(probe.inner.code_buffer.len() + 64, 16);
        let res = a.assemble_options(addr, opt).expect("assemble");
        let bytes = &res.inner.code_buffer;
        assert!(bytes.len() <= probe.inner.code_buffer.len() + 64);
        // SAFETY: freshly allocated RWX memory inside our region.
        unsafe { core::ptr::copy_nonoverlapping(bytes.as_ptr(), addr as *mut u8, bytes.len()) };
        (addr, labels.iter().map(|l| res.label_ip(l).expect("label")).collect())
    }

    pub fn emit(&mut self, a: &mut CodeAssembler) -> u64 {
        self.emit_labels(a, &[]).0
    }
}

impl Drop for LowMem {
    fn drop(&mut self) {
        unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
    }
}

pub fn gpr64(i: usize) -> AsmRegister64 {
    [rax, rcx, rdx, rbx, rsp, rbp, rsi, rdi, r8, r9, r10, r11, r12, r13, r14, r15][i]
}

/// Absolute memory operand (SIB no-base disp32 in 64-bit mode).
pub fn abs(addr: u64) -> AsmMemoryOperand {
    assert!(addr < 0x8000_0000);
    qword_ptr(addr)
}

pub struct Stubs {
    /// `extern "win64" fn() -> u64`: enters the guest at ctx.rip and returns ctx.reason.
    pub enter: u64,
    /// Same as `enter`, but far-jumps to the 16:32 pointer at OFF_FAR (compatibility mode).
    pub enter32: u64,
    /// Jump target for cache code: saves guest state and returns to the host.
    pub exit: u64,
    /// Like `exit`, but assumes guest GPRs and RFLAGS are already in the context and RSP is the host
    /// stack (used by the VEH redirect path, which captures them from the CONTEXT record).
    pub exit_from_handler: u64,
}

/// Host-saved frame on the host stack: 10 XMMs + mxcsr/fpcw, padded.
const XMM_AREA: i32 = 10 * 16 + 16;
const XMM_NV: [AsmRegisterXmm; 10] = [xmm6, xmm7, xmm8, xmm9, xmm10, xmm11, xmm12, xmm13, xmm14, xmm15];

pub fn build_stubs(mem: &mut LowMem, ctx: u64, use_xsave: bool) -> Stubs {
    build_stubs_opts(mem, ctx, use_xsave, false)
}

pub fn build_stubs_opts(mem: &mut LowMem, ctx: u64, use_xsave: bool, teb_swap: bool) -> Stubs {
    build_stubs_full(mem, ctx, StubOpts { xsave: use_xsave, teb_swap, own_fs: false })
}

#[derive(Clone, Copy)]
pub struct StubOpts {
    pub xsave: bool,
    pub teb_swap: bool,
    /// Context strategy C1: FS base = context block while guest code runs (host FS base saved in
    /// scratch[7] and restored on exit).
    pub own_fs: bool,
}

pub const OFF_HOST_FSBASE: u64 = 0x0F0;

/// `teb_swap`: while guest code runs, the host TEB's stack bounds describe the guest stack, so the
/// kernel's stack growth and guard handling work for guest-stack faults (omp-agent probe, S2c).
pub fn build_stubs_full(mem: &mut LowMem, ctx: u64, opts: StubOpts) -> Stubs {
    let StubOpts { xsave: use_xsave, teb_swap, own_fs } = opts;
    let caps = umi::host::detect();
    // Spike prerequisites; the engine must turn these into explicit init errors.
    assert!(caps.xsave_size as usize <= XSAVE_CAPACITY, "XSAVE area larger than the spike's fixed buffer");
    assert!(caps.user_shadow_stack == Some(false), "user shadow stack active or unknown: generated call/ret paths unsafe");

    let c = |off: u64| abs(ctx + off);

    // ---- enter / enter32 (identical except for the final jump) ----
    let enter_body = || {
        let mut a = CodeAssembler::new(64).unwrap();
        for r in [rbx, rbp, rdi, rsi, r12, r13, r14, r15] {
            a.push(r).unwrap();
        }
        // After the return address and 8 pushes, rsp is 8 mod 16; subtracting XMM_AREA + 8 aligns it.
        a.sub(rsp, XMM_AREA + 8).unwrap();
        for i in 0..10 {
            a.movdqu(xmmword_ptr(rsp + i * 16), XMM_NV[i as usize]).unwrap();
        }
        a.stmxcsr(dword_ptr(rsp + 160)).unwrap();
        a.fnstcw(word_ptr(rsp + 164)).unwrap();
        a.mov(c(OFF_HOST_RSP), rsp).unwrap();
        if teb_swap {
            for (i, &f) in TEB_STACK_FIELDS.iter().enumerate() {
                let i = i as u64 * 8;
                a.mov(rax, qword_ptr(f).gs()).unwrap();
                a.mov(c(OFF_HOST_TEB_STACK + i), rax).unwrap();
                a.mov(rax, c(OFF_GUEST_TEB_STACK + i)).unwrap();
                a.mov(qword_ptr(f).gs(), rax).unwrap();
            }
        }
        if own_fs {
            a.rdfsbase(rax).unwrap();
            a.mov(c(OFF_HOST_FSBASE), rax).unwrap();
            a.mov(eax, ctx as u32).unwrap();
            a.wrfsbase(rax).unwrap();
        }
        if use_xsave {
            a.mov(eax, dword_ptr(ctx + OFF_XSAVE_MASK)).unwrap();
            a.mov(edx, dword_ptr(ctx + OFF_XSAVE_MASK + 4)).unwrap();
            a.xrstor64(ptr(ctx + OFF_XSAVE)).unwrap();
        }
        // RFLAGS via the host stack, so the guest stack is never touched.
        a.push(c(OFF_RFLAGS)).unwrap();
        a.popfq().unwrap();
        for i in (0..16).filter(|&i| i != 4) {
            a.mov(gpr64(i), c(OFF_GPR + i as u64 * 8)).unwrap();
        }
        a.mov(rsp, c(OFF_GPR + 4 * 8)).unwrap();
        a
    };
    let mut a = enter_body();
    a.jmp(c(OFF_RIP)).unwrap();
    let enter = mem.emit(&mut a);
    let mut a = enter_body();
    far_jmp_compat(&mut a, ctx + OFF_FAR);
    let enter32 = mem.emit(&mut a);

    // ---- exit (from cache code, with guest state live in registers) ----
    let mut a = CodeAssembler::new(64).unwrap();
    for i in 0..16 {
        a.mov(c(OFF_GPR + i as u64 * 8), gpr64(i)).unwrap();
    }
    a.mov(rsp, c(OFF_HOST_RSP)).unwrap();
    a.pushfq().unwrap();
    a.pop(c(OFF_RFLAGS)).unwrap();
    let mut tail = a.create_label();
    a.jmp(tail).unwrap();

    // ---- exit_from_handler: GPRs/RFLAGS already saved; switch to the host stack ----
    let mut efh = a.create_label();
    a.set_label(&mut efh).unwrap();
    a.mov(rsp, c(OFF_HOST_RSP)).unwrap();

    a.set_label(&mut tail).unwrap();
    if use_xsave {
        a.mov(eax, dword_ptr(ctx + OFF_XSAVE_MASK)).unwrap();
        a.mov(edx, dword_ptr(ctx + OFF_XSAVE_MASK + 4)).unwrap();
        if caps.xsaveopt {
            a.xsaveopt64(ptr(ctx + OFF_XSAVE)).unwrap();
        } else {
            a.xsave64(ptr(ctx + OFF_XSAVE)).unwrap();
        }
    }
    if own_fs {
        a.mov(rax, c(OFF_HOST_FSBASE)).unwrap();
        a.wrfsbase(rax).unwrap();
    }
    if teb_swap {
        for (i, &f) in TEB_STACK_FIELDS.iter().enumerate() {
            a.mov(rax, c(OFF_HOST_TEB_STACK + i as u64 * 8)).unwrap();
            a.mov(qword_ptr(f).gs(), rax).unwrap();
        }
    }
    a.ldmxcsr(dword_ptr(rsp + 160)).unwrap();
    a.fldcw(word_ptr(rsp + 164)).unwrap();
    for i in 0..10 {
        a.movdqu(XMM_NV[i as usize], xmmword_ptr(rsp + i * 16)).unwrap();
    }
    a.add(rsp, XMM_AREA + 8).unwrap();
    for r in [r15, r14, r13, r12, rsi, rdi, rbp, rbx] {
        a.pop(r).unwrap();
    }
    a.cld().unwrap();
    a.mov(rax, c(OFF_REASON)).unwrap();
    a.ret().unwrap();
    let (exit, l) = mem.emit_labels(&mut a, &[efh]);

    Stubs { enter, enter32, exit, exit_from_handler: l[0] }
}

/// Allocate and initialize a context block in low memory.
pub fn new_context(mem: &mut LowMem, xcr0: u64) -> &'static mut Context {
    let p = mem.alloc(core::mem::size_of::<Context>(), 64) as *mut Context;
    // SAFETY: fresh zeroed (VirtualAlloc) memory, properly aligned. It lives as long as `mem`; the
    // spikes keep `mem` alive for the whole run.
    let ctx = unsafe { &mut *p };
    ctx.rflags = 0x202;
    ctx.xsave_mask = xcr0;
    // A valid initial XSAVE image: legacy FCW=0x37F, MXCSR=0x1F80, XSTATE_BV=0 (init state).
    ctx.xsave[0..2].copy_from_slice(&0x037Fu16.to_le_bytes());
    ctx.xsave[24..28].copy_from_slice(&0x1F80u32.to_le_bytes());
    ctx
}

pub fn call_enter(stubs: &Stubs) -> u64 {
    // SAFETY: the enter stub follows the Win64 ABI and returns through the exit stub.
    let f: extern "win64" fn() -> u64 = unsafe { core::mem::transmute(stubs.enter as usize) };
    f()
}

/// Enter at a 32-bit compatibility-mode address (selector 0x23).
pub fn call_enter32(stubs: &Stubs, ctx: &mut Context, eip: u32) -> u64 {
    ctx.scratch[0] = u64::from(eip) | (0x23u64 << 32);
    // SAFETY: as for `call_enter`.
    let f: extern "win64" fn() -> u64 = unsafe { core::mem::transmute(stubs.enter32 as usize) };
    f()
}

pub fn rdtsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

/// Far-jump into compatibility mode through the m16:32 at `ptr` (absolute disp32), reloading SS first:
/// after a SYSRET following an interrupt, AMD CPUs can leave SS's hidden state unusable, which only
/// compatibility-mode stack accesses notice (the engine's stubs do the same).
pub fn far_jmp_compat(a: &mut CodeAssembler, ptr: u64) {
    let sel: u16;
    // SAFETY: reading a segment register has no side effects.
    unsafe { core::arch::asm!("mov {0:x}, ss", out(reg) sel, options(nomem, nostack, preserves_flags)) };
    let mut ss_sel = a.create_label();
    let mut go = a.create_label();
    a.mov(ss, word_ptr(ss_sel)).unwrap();
    a.jmp(go).unwrap();
    a.set_label(&mut ss_sel).unwrap();
    a.dw(&[sel]).unwrap();
    a.set_label(&mut go).unwrap();
    // jmp far m16:32 = FF /5, modrm 0x2C (mod 00, reg 5, rm 100 -> SIB), SIB 0x25 (absolute disp32).
    let mut bytes = vec![0xFF, 0x2C, 0x25];
    bytes.extend_from_slice(&(ptr as u32).to_le_bytes());
    a.db(&bytes).unwrap();
}
