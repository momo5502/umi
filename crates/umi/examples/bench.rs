//! End-to-end benchmark: native vs. Umi on real compiled code and on the S5 micro-kernels.
//!
//!   cargo run -p umi --release --example bench
//!
//! The Rust workloads run *this binary's own functions* under Umi (`Engine::set_host_code`): the
//! guest executes the host's code pages and touches host data directly (identity memory), on its
//! own guest stack, with its GS base pointing at the real TEB.

use iced_x86::code_asm::*;
use std::hint::black_box;
use umi::{reg, Engine, Exit, Prot, Vcpu};

#[inline(never)]
extern "win64" fn fib(n: u64) -> u64 {
    if n < 2 {
        n
    } else {
        fib(n - 1) + fib(n - 2)
    }
}

#[inline(never)]
extern "win64" fn sort(ptr: *mut u32, len: usize) -> u64 {
    // SAFETY: the caller passes a valid buffer.
    let v = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
    v.sort_unstable();
    u64::from(v[len / 2])
}

#[inline(never)]
extern "win64" fn hash(ptr: *const u8, len: usize) -> u64 {
    // SAFETY: the caller passes a valid buffer.
    let b = unsafe { core::slice::from_raw_parts(ptr, len) };
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for _ in 0..16 {
        for &x in b {
            h = (h ^ u64::from(x)).wrapping_mul(0x100_0000_01b3);
        }
    }
    h
}

fn rdtsc() -> u64 {
    unsafe { core::arch::x86_64::_rdtsc() }
}

struct Runner {
    engine: std::sync::Arc<Engine>,
    cpu: Vcpu,
    sentinel: u64,
    stack_top: u64,
}

const SENTINEL: u64 = 0x0B00_0000;
const STACK: u64 = 0x0B10_0000;
const STACK_SIZE: u64 = 8 << 20;

impl Runner {
    fn new() -> Self {
        let engine = Engine::new().unwrap();
        engine.set_host_code(true);
        engine.map(SENTINEL, 0x1000, Prot::RX).unwrap();
        engine.write(SENTINEL, &[0x0F, 0x05]).unwrap(); // syscall: "returned to the host"
        engine.map(STACK, STACK_SIZE, Prot::RW).unwrap();
        let mut cpu = Vcpu::new(&engine).unwrap();
        let top = STACK + STACK_SIZE;
        cpu.set_guest_stack(Some((top, STACK, STACK)));
        let teb: u64;
        unsafe { core::arch::asm!("mov {}, gs:[0x30]", out(reg) teb) };
        cpu.state_mut().gs_base = teb;
        Runner { engine, cpu, sentinel: SENTINEL, stack_top: top - 0x1000 }
    }

    /// Call a Win64 function at `f` with up to two arguments, under Umi.
    fn call(&mut self, f: u64, a0: u64, a1: u64) -> u64 {
        // Return address at a 16-byte-aligned-minus-8 slot, as after a `call`; the callee may use the
        // 32 bytes of shadow space above it.
        let ret_slot = self.stack_top - 0x28;
        self.engine.write(ret_slot, &self.sentinel.to_le_bytes()).unwrap();
        let s = self.cpu.state_mut();
        s.gpr[reg::RSP] = ret_slot;
        s.gpr[reg::RCX] = a0;
        s.gpr[reg::RDX] = a1;
        s.rip = f;
        match self.cpu.run() {
            Exit::Syscall { pc, .. } if pc == self.sentinel => self.cpu.state().gpr[reg::RAX],
            e => panic!("guest stopped unexpectedly: {e:?}"),
        }
    }
}

fn report(name: &str, native: f64, cold: f64, warm: f64) {
    println!("  {name:<26} native {native:>13.0}   umi cold {cold:>13.0} ({:>5.2}x)   warm {warm:>13.0} ({:>5.2}x)", cold / native, warm / native);
}

fn time<R>(f: impl FnOnce() -> R) -> (f64, R) {
    let t0 = rdtsc();
    let r = f();
    ((rdtsc() - t0) as f64, r)
}

fn best<R: PartialEq + core::fmt::Debug>(mut f: impl FnMut() -> R, n: usize) -> (f64, R) {
    let mut best = f64::MAX;
    let mut out = None;
    for _ in 0..n {
        let (t, r) = time(&mut f);
        best = best.min(t);
        if let Some(o) = &out {
            assert_eq!(o, &r);
        }
        out = Some(r);
    }
    (best, out.unwrap())
}

fn main() {
    println!("TSC cycles per run (best of 5; cold = first run including translation):");
    let mut r = Runner::new();

    // fib(27): ~630k calls, call/ret dominated.
    let (n, nv) = best(|| fib(black_box(27)), 5);
    let (c, cv) = time(|| r.call(fib as *const () as u64, 27, 0));
    let (w, wv) = best(|| r.call(fib as *const () as u64, 27, 0), 5);
    assert_eq!((nv, cv), (wv, wv));
    report("fib(27) (calls)", n, c, w);

    // sort 1M u32.
    let mut seed = 0x1234_5678u32;
    let data: Vec<u32> = (0..1 << 20)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        })
        .collect();
    let mut buf = data.clone();
    let (n, nv) = best(
        || {
            buf.copy_from_slice(&data);
            sort(buf.as_mut_ptr(), buf.len())
        },
        5,
    );
    let mut run_sort = |r: &mut Runner| {
        buf.copy_from_slice(&data);
        r.call(sort as *const () as u64, buf.as_mut_ptr() as u64, buf.len() as u64)
    };
    let (c, cv) = time(|| run_sort(&mut r));
    let (w, wv) = best(|| run_sort(&mut r), 5);
    assert_eq!((nv, cv), (wv, wv));
    // Untimed: the guest-sorted buffer must equal a natively sorted reference element for element.
    let mut reference = data.clone();
    reference.sort_unstable();
    assert!(buf == reference, "guest sort result differs from the native reference");
    report("sort 1M u32 (branches)", n, c, w);
    println!("  (sort timings include copying the 4 MiB input; 'cold' = first call on an existing vCPU)");

    // FNV hash over 256 KiB x 16: a straight-line inner loop.
    let bytes: Vec<u8> = data.iter().take(1 << 16).flat_map(|v| v.to_le_bytes()).collect();
    let (n, nv) = best(|| hash(bytes.as_ptr(), bytes.len()), 5);
    let (c, cv) = time(|| r.call(hash as *const () as u64, bytes.as_ptr() as u64, bytes.len() as u64));
    let (w, wv) = best(|| r.call(hash as *const () as u64, bytes.as_ptr() as u64, bytes.len() as u64), 5);
    assert_eq!((nv, cv), (wv, wv));
    report("fnv hash 4 MiB (ALU loop)", n, c, w);

    // msvcrt qsort of 200k u32 with a Rust comparator: real-library call/return traffic (every
    // comparison is an indirect call from msvcrt into translated Rust code and a return).
    {
        use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryA};
        extern "C" fn cmp(a: *const u32, b: *const u32) -> i32 {
            unsafe { (*a).cmp(&*b) as i32 }
        }
        let qsort = unsafe {
            let m = LoadLibraryA(c"msvcrt.dll".as_ptr() as _);
            GetProcAddress(m, c"qsort".as_ptr() as _).unwrap() as usize
        };
        let native_qsort: extern "C" fn(*mut u32, usize, usize, extern "C" fn(*const u32, *const u32) -> i32) =
            unsafe { core::mem::transmute(qsort) };
        let input: Vec<u32> = data.iter().take(200_000).copied().collect();
        let mut q = input.clone();
        let (n, _) = best(
            || {
                q.copy_from_slice(&input);
                native_qsort(q.as_mut_ptr(), q.len(), 4, cmp);
            },
            5,
        );
        // qsort's 3rd/4th arguments go in r8/r9; Runner::call sets only rcx/rdx.
        let cmp_addr = cmp as *const () as u64;
        let mut run = |r: &mut Runner| {
            q.copy_from_slice(&input);
            r.cpu.state_mut().gpr[reg::R8] = 4;
            r.cpu.state_mut().gpr[reg::R9] = cmp_addr;
            r.call(qsort as u64, q.as_mut_ptr() as u64, q.len() as u64);
        };
        let (c, _) = time(|| run(&mut r));
        let (w, _) = best(|| run(&mut r), 5);
        let mut reference = input.clone();
        reference.sort_unstable();
        assert!(q == reference, "guest qsort result differs");
        report("msvcrt qsort 200k + cb", n, c, w);
    }

    // S5 kernels as guest code: call/ret loop and 4-way indirect jump table, 20M iterations.
    let kernels = Kernels::new(&r.engine);
    for (name, f) in [("call/ret kernel 20M", kernels.call), ("jump table kernel 20M", kernels.jt)] {
        let native: extern "win64" fn(u64) -> u64 = unsafe { core::mem::transmute(f as usize) };
        let (n, nv) = best(|| native(black_box(20_000_000)), 5);
        let (c, cv) = time(|| r.call(f, 20_000_000, 0));
        let (w, wv) = best(|| r.call(f, 20_000_000, 0), 5);
        assert_eq!((nv, cv), (wv, wv));
        report(name, n, c, w);
    }
    println!("  stats: {:?}", r.cpu.stats);
}

/// The S5 kernels, assembled into host-executable memory (so they run natively too).
struct Kernels {
    call: u64,
    jt: u64,
}

impl Kernels {
    fn new(engine: &Engine) -> Self {
        use windows_sys::Win32::System::Memory::{VirtualAlloc, MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE};
        let _ = engine;
        let mem = unsafe { VirtualAlloc(core::ptr::null(), 0x2000, MEM_RESERVE | MEM_COMMIT, PAGE_EXECUTE_READWRITE) } as u64;
        let put = |at: u64, a: &mut CodeAssembler| {
            let b = a.assemble(at).unwrap();
            unsafe { core::ptr::copy_nonoverlapping(b.as_ptr(), at as *mut u8, b.len()) };
        };
        let mut a = CodeAssembler::new(64).unwrap();
        let (mut f, mut top) = (a.create_label(), a.create_label());
        a.xor(eax, eax).unwrap();
        a.mov(r8, rcx).unwrap();
        a.set_label(&mut top).unwrap();
        a.call(f).unwrap();
        a.sub(r8, 1).unwrap();
        a.jnz(top).unwrap();
        a.ret().unwrap();
        a.set_label(&mut f).unwrap();
        a.add(rax, 1).unwrap();
        a.ret().unwrap();
        put(mem, &mut a);

        let jt_mem = mem + 0x1000;
        let table = jt_mem + 0x800;
        let mut a = CodeAssembler::new(64).unwrap();
        let mut t: Vec<CodeLabel> = (0..4).map(|_| a.create_label()).collect();
        let (mut next, mut done) = (a.create_label(), a.create_label());
        a.xor(eax, eax).unwrap();
        a.mov(r8, rcx).unwrap();
        a.jmp(next).unwrap();
        for (k, l) in t.iter_mut().enumerate() {
            a.set_label(l).unwrap();
            a.add(rax, k as i32 + 1).unwrap();
            a.jmp(next).unwrap();
        }
        a.set_label(&mut next).unwrap();
        a.sub(r8, 1).unwrap();
        a.js(done).unwrap();
        a.mov(rdx, r8).unwrap();
        a.and(edx, 3).unwrap();
        a.mov(r9, table).unwrap();
        a.jmp(qword_ptr(r9 + rdx * 8)).unwrap();
        a.set_label(&mut done).unwrap();
        a.ret().unwrap();
        let res = a.assemble_options(jt_mem, iced_x86::BlockEncoderOptions::RETURN_NEW_INSTRUCTION_OFFSETS).unwrap();
        unsafe { core::ptr::copy_nonoverlapping(res.inner.code_buffer.as_ptr(), jt_mem as *mut u8, res.inner.code_buffer.len()) };
        for (k, l) in t.iter().enumerate() {
            unsafe { *((table + k as u64 * 8) as *mut u64) = res.label_ip(l).unwrap() };
        }
        Kernels { call: mem, jt: jt_mem }
    }
}
