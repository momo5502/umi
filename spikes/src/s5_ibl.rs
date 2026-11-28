//! S5: indirect-branch lookup (IBL) cost vs. native, on hand-translated code.
//!
//! The IBL sequence is FLAGS-free, so translated code never clobbers guest flags:
//!   spill rax/rcx (C2 absolute slots)
//!   movzx eax, T16 ; lea rax,[rax+rax] ; lea rax,[TABLE + rax*8]   ; 16-byte entry for the low 16 bits
//!   mov rcx,[rax] ; lea rcx,[rcx+T] ; jrcxz hit                    ; entries store -guest_pc
//!   miss: (not exercised)    hit: mov rax,[rax+8] ; mov [slot],rax ; reload rcx/rax ; jmp [slot]
//! `ret` pops the guest return address into a spill slot first and uses T = rdx.
//! A translated `call` pushes the *guest* return PC and jumps directly to the translated callee.
//!
//! Workloads: (1) call/ret in a loop, (2) a 4-way indirect jump table.

use crate::rt::*;
use iced_x86::code_asm::*;

const ENTRIES: u64 = 1 << 16;

struct Ibl {
    table: u64,
    slots: u64, // [0]=rax [1]=rcx [2]=rdx [3]=jump target [4]=popped return address
}

impl Ibl {
    fn insert(&self, guest: u64, host: u64) {
        let e = self.table + (guest & 0xFFFF) * 16;
        unsafe {
            *(e as *mut u64) = guest.wrapping_neg();
            *((e + 8) as *mut u64) = host;
        }
    }

    /// Emit a lookup for the target in `t` (64-bit register, left unchanged).
    fn lookup(&self, a: &mut CodeAssembler, t: AsmRegister64, t16: AsmRegister16) {
        let s = |i: u64| qword_ptr(self.slots + i * 8);
        let mut hit = a.create_label();
        a.mov(s(0), rax).unwrap();
        a.mov(s(1), rcx).unwrap();
        a.movzx(eax, t16).unwrap();
        a.lea(rax, qword_ptr(rax + rax)).unwrap();
        a.lea(rax, qword_ptr(rax * 8 + self.table as i32)).unwrap();
        a.mov(rcx, qword_ptr(rax)).unwrap();
        a.lea(rcx, qword_ptr(rcx + t)).unwrap();
        a.jrcxz(hit).unwrap();
        a.ud2().unwrap(); // a miss would exit to the dispatcher; never taken here
        a.set_label(&mut hit).unwrap();
        a.mov(rax, qword_ptr(rax + 8)).unwrap();
        a.mov(s(3), rax).unwrap();
        a.mov(rcx, s(1)).unwrap();
        a.mov(rax, s(0)).unwrap();
        a.jmp(s(3)).unwrap();
    }

    /// Translated `ret`: target popped from the guest stack; rdx is the lookup register.
    fn ret(&self, a: &mut CodeAssembler) {
        let s = |i: u64| qword_ptr(self.slots + i * 8);
        a.mov(s(2), rdx).unwrap();
        a.pop(rdx).unwrap();
        // lookup() only jumps; rdx must be restored on the hit path, so inline a variant.
        let mut hit = a.create_label();
        a.mov(s(0), rax).unwrap();
        a.mov(s(1), rcx).unwrap();
        a.movzx(eax, dx).unwrap();
        a.lea(rax, qword_ptr(rax + rax)).unwrap();
        a.lea(rax, qword_ptr(rax * 8 + self.table as i32)).unwrap();
        a.mov(rcx, qword_ptr(rax)).unwrap();
        a.lea(rcx, qword_ptr(rcx + rdx)).unwrap();
        a.jrcxz(hit).unwrap();
        a.ud2().unwrap();
        a.set_label(&mut hit).unwrap();
        a.mov(rax, qword_ptr(rax + 8)).unwrap();
        a.mov(s(3), rax).unwrap();
        a.mov(rcx, s(1)).unwrap();
        a.mov(rax, s(0)).unwrap();
        a.mov(rdx, s(2)).unwrap();
        a.jmp(s(3)).unwrap();
    }
}

type Bench = extern "win64" fn(u64) -> u64;

fn time(f: Bench, n: u64) -> (f64, u64) {
    f(1000);
    let mut best = f64::MAX;
    let mut r = 0;
    for _ in 0..5 {
        let t0 = rdtsc();
        r = f(n);
        best = best.min((rdtsc() - t0) as f64 / n as f64);
    }
    (best, r)
}

pub fn run() -> bool {
    let mut mem = LowMem::new(4 << 20);
    let table = mem.alloc((ENTRIES * 16) as usize, 64);
    let slots = mem.alloc(64, 64);
    let ibl = Ibl { table, slots };
    const N: u64 = 20_000_000;
    let mut ok = true;

    // ---- 1) call/ret ----
    // Native: loop { call f } with f: add rax,1 ; ret
    let native_call = {
        let mut a = CodeAssembler::new(64).unwrap();
        let mut f = a.create_label();
        let mut top = a.create_label();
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
        mem.emit(&mut a)
    };
    // Translated: push guest_ret ; jmp f_t  ...  f_t: add rax,1 ; IBL-ret
    const GUEST_RET: u64 = 0x0123_4560;
    let translated_call = {
        let mut a = CodeAssembler::new(64).unwrap();
        let mut f = a.create_label();
        let mut top = a.create_label();
        let mut cont = a.create_label();
        a.xor(eax, eax).unwrap();
        a.mov(r8, rcx).unwrap();
        a.set_label(&mut top).unwrap();
        a.push(GUEST_RET as i32).unwrap();
        a.jmp(f).unwrap();
        a.set_label(&mut cont).unwrap();
        a.sub(r8, 1).unwrap();
        a.jnz(top).unwrap();
        a.ret().unwrap();
        a.set_label(&mut f).unwrap();
        a.add(rax, 1).unwrap();
        ibl.ret(&mut a);
        let (addr, l) = mem.emit_labels(&mut a, &[cont]);
        ibl.insert(GUEST_RET, l[0]);
        addr
    };
    let (cn, rn) = time(unsafe { core::mem::transmute::<usize, Bench>(native_call as usize) }, N);
    let (ct, rt_) = time(unsafe { core::mem::transmute::<usize, Bench>(translated_call as usize) }, N);
    ok &= rn == N && rt_ == N;
    println!("  call/ret loop       native {cn:6.2}  translated {ct:6.2}  TSC cycles/iter  ({:.2}x)", ct / cn);

    // ---- 2) 4-way indirect jump table (pattern 0,1,2,3,...) ----
    // Targets do add rax,k; then dispatch the next target through the table: jmp rdx.
    let build_jt = |mem: &mut LowMem, translated: bool, jt_guest: &mut [u64; 4]| -> u64 {
        let jt = mem.alloc(32, 64);
        let mut a = CodeAssembler::new(64).unwrap();
        let mut targets: Vec<CodeLabel> = (0..4).map(|_| a.create_label()).collect();
        let mut done = a.create_label();
        let mut next = a.create_label();
        a.xor(eax, eax).unwrap();
        a.mov(r8, rcx).unwrap();
        a.jmp(next).unwrap();
        for (k, t) in targets.iter_mut().enumerate() {
            a.set_label(t).unwrap();
            a.add(rax, k as i32 + 1).unwrap();
            a.jmp(next).unwrap();
        }
        a.set_label(&mut next).unwrap();
        a.sub(r8, 1).unwrap();
        a.js(done).unwrap();
        a.mov(rdx, r8).unwrap();
        a.and(edx, 3).unwrap();
        a.mov(rdx, qword_ptr(rdx * 8 + jt as i32)).unwrap();
        if translated {
            ibl.lookup(&mut a, rdx, dx);
        } else {
            a.jmp(rdx).unwrap();
        }
        a.set_label(&mut done).unwrap();
        a.ret().unwrap();
        let (addr, l) = mem.emit_labels(&mut a, &targets);
        for k in 0..4 {
            if translated {
                // Guest addresses are the native version's targets; map them to our copies.
                ibl.insert(jt_guest[k], l[k]);
                unsafe { *((jt + k as u64 * 8) as *mut u64) = jt_guest[k] };
            } else {
                jt_guest[k] = l[k];
                unsafe { *((jt + k as u64 * 8) as *mut u64) = l[k] };
            }
        }
        addr
    };
    let mut guest = [0u64; 4];
    let native_jt = build_jt(&mut mem, false, &mut guest);
    let translated_jt = build_jt(&mut mem, true, &mut guest);
    let (jn, rjn) = time(unsafe { core::mem::transmute::<usize, Bench>(native_jt as usize) }, N);
    let (jt_, rjt) = time(unsafe { core::mem::transmute::<usize, Bench>(translated_jt as usize) }, N);
    ok &= rjn == rjt && rjn > 0;
    println!("  indirect jmp table  native {jn:6.2}  translated {jt_:6.2}  TSC cycles/iter  ({:.2}x)", jt_ / jn);
    println!("  (straight-line code is copied verbatim, so no IBL overhead applies to it)");
    ok
}
