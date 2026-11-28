#![cfg(windows)]

//! Differential tests on real Windows library code: the same msvcrt / ntdll functions called natively
//! and under Umi (host-code mode, guest GS = the real TEB), with results compared. Exercises the
//! translator on large compiler- and hand-written code (SSE, string ops, TEB/TLS access, callbacks).
//! Range 0x0D00_0000..0x0DF0_0000.

use std::ffi::CString;
use std::sync::Arc;
use umi::{reg, Engine, Exit, Prot, Vcpu};
use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};

const SENTINEL: u64 = 0x0D00_0000;
const STACK: u64 = 0x0D10_0000;
const STACK_SIZE: u64 = 4 << 20;

struct Runner {
    engine: Arc<Engine>,
    cpu: Vcpu,
}

impl Runner {
    fn new(base_offset: u64) -> Self {
        let engine = Engine::new().unwrap();
        engine.set_host_code(true);
        let sentinel = SENTINEL + base_offset;
        let stack = STACK + base_offset;
        engine.map(sentinel, 0x1000, Prot::RX).unwrap();
        engine.write(sentinel, &[0x0F, 0x05]).unwrap();
        engine.map(stack, STACK_SIZE, Prot::RW).unwrap();
        let mut cpu = Vcpu::new(&engine).unwrap();
        let top = stack + STACK_SIZE;
        cpu.set_guest_stack(Some((top, stack, stack)));
        let teb: u64;
        unsafe { core::arch::asm!("mov {}, gs:[0x30]", out(reg) teb) };
        cpu.state_mut().gs_base = teb;
        let _ = sentinel;
        Runner { engine, cpu }
    }

    /// Win64 call with up to 4 register arguments and `stack_args` beyond.
    fn call(&mut self, f: usize, args: &[u64], base_offset: u64) -> u64 {
        let sentinel = SENTINEL + base_offset;
        let top = STACK + base_offset + STACK_SIZE - 0x1000;
        // Layout at call: [rsp] = return, [rsp+8..+0x28] shadow, then stack args.
        let extra = args.len().saturating_sub(4);
        let ret_slot = (top - 0x28 - extra as u64 * 8) & !0xF;
        let ret_slot = ret_slot - 8; // rsp % 16 == 8 at function entry
        self.engine.write(ret_slot, &sentinel.to_le_bytes()).unwrap();
        for (i, a) in args.iter().enumerate().skip(4) {
            self.engine.write(ret_slot + 0x28 + (i as u64 - 4) * 8, &a.to_le_bytes()).unwrap();
        }
        let s = self.cpu.state_mut();
        s.gpr[reg::RSP] = ret_slot;
        for (i, r) in [reg::RCX, reg::RDX, reg::R8, reg::R9].iter().enumerate() {
            s.gpr[*r] = args.get(i).copied().unwrap_or(0);
        }
        s.rip = f as u64;
        match self.cpu.run() {
            Exit::Syscall { pc, .. } if pc == sentinel => self.cpu.state().gpr[reg::RAX],
            e => panic!("guest stopped in {f:#x}: {e:?}"),
        }
    }
}

fn proc(dll: &str, name: &str) -> usize {
    let d = CString::new(dll).unwrap();
    let n = CString::new(name).unwrap();
    unsafe {
        let m = LoadLibraryA(d.as_ptr() as _);
        assert!(!m.is_null(), "{dll}");
        GetProcAddress(m, n.as_ptr() as _).unwrap_or_else(|| panic!("{dll}!{name}")) as usize
    }
}

#[test]
fn msvcrt_sprintf_matches_native() {
    let mut r = Runner::new(0);
    let sprintf = proc("msvcrt.dll", "sprintf");
    let fmt = CString::new("%d|%5.2f|%s|%x|%-6s|%e").unwrap();
    let s = CString::new("umi").unwrap();
    let pi: f64 = core::f64::consts::PI;
    let args = |buf: &mut [u8; 256]| -> Vec<u64> {
        vec![buf.as_mut_ptr() as u64, fmt.as_ptr() as u64, (-12345i64) as u64, pi.to_bits(), s.as_ptr() as u64, 0xBEEF, s.as_ptr() as u64, 1.5e-7f64.to_bits()]
    };
    let mut native = [0u8; 256];
    let f: extern "C" fn(*mut u8, *const i8, ...) -> i32 = unsafe { core::mem::transmute(sprintf) };
    let n_native = f(native.as_mut_ptr(), fmt.as_ptr(), -12345i32, pi, s.as_ptr(), 0xBEEFu32, s.as_ptr(), 1.5e-7f64);
    let mut guest = [0u8; 256];
    // Varargs floats travel in both the integer and XMM register for the first four arguments.
    r.cpu.set_xmm(3, u128::from(pi.to_bits()));
    let a = args(&mut guest);
    let n_guest = r.call(sprintf, &a, 0) as i32;
    assert_eq!(n_guest, n_native);
    assert_eq!(&guest[..n_native as usize], &native[..n_native as usize], "{:?}", String::from_utf8_lossy(&guest[..64]));
}

extern "C" fn cmp_u32(a: *const u32, b: *const u32) -> i32 {
    unsafe { (*a).cmp(&*b) as i32 }
}

#[test]
fn msvcrt_qsort_with_a_callback() {
    let mut r = Runner::new(0x100_0000);
    let qsort = proc("msvcrt.dll", "qsort");
    let mut seed = 7u32;
    let data: Vec<u32> = (0..20_000)
        .map(|_| {
            seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
            seed >> 4
        })
        .collect();
    let mut guest = data.clone();
    r.call(qsort, &[guest.as_mut_ptr() as u64, guest.len() as u64, 4, cmp_u32 as *const () as u64], 0x100_0000);
    let mut native = data.clone();
    native.sort_unstable();
    assert_eq!(guest, native);
}

#[test]
fn msvcrt_strtod_and_memmove() {
    let mut r = Runner::new(0x200_0000);
    let strtod = proc("msvcrt.dll", "strtod");
    for text in ["3.14159", "-2.5e10", "1e-300", "0x1p3", "  42xyz", "inf"] {
        let c = CString::new(text).unwrap();
        let f: extern "C" fn(*const i8, *mut *const i8) -> f64 = unsafe { core::mem::transmute(strtod) };
        let native = f(c.as_ptr(), core::ptr::null_mut());
        r.call(strtod, &[c.as_ptr() as u64, 0], 0x200_0000);
        let guest = f64::from_bits(r.cpu.xmm(0) as u64);
        assert!(guest == native || (guest.is_nan() && native.is_nan()), "{text}: {guest} vs {native}");
    }
    let memmove = proc("msvcrt.dll", "memmove");
    let mut buf: Vec<u8> = (0..100_000u32).map(|i| (i * 7) as u8).collect();
    let mut want = buf.clone();
    want.copy_within(0..90_000, 3);
    r.call(memmove, &[buf.as_mut_ptr() as u64 + 3, buf.as_ptr() as u64, 90_000], 0x200_0000);
    assert_eq!(buf, want);
}

#[test]
fn ntdll_crc32_and_strings() {
    let mut r = Runner::new(0x300_0000);
    let crc = proc("ntdll.dll", "RtlComputeCrc32");
    let data: Vec<u8> = (0..65_536u32).map(|i| (i ^ (i >> 5)) as u8).collect();
    let f: extern "system" fn(u32, *const u8, u32) -> u32 = unsafe { core::mem::transmute(crc) };
    let native = f(0, data.as_ptr(), data.len() as u32);
    let guest = r.call(crc, &[0, data.as_ptr() as u64, data.len() as u64], 0x300_0000) as u32;
    assert_eq!(guest, native);

    let strlen = proc("ntdll.dll", "strlen");
    let s = CString::new("x".repeat(1000)).unwrap();
    assert_eq!(r.call(strlen, &[s.as_ptr() as u64], 0x300_0000), 1000);
}
