//! umi-run: run a raw code blob under Umi and report every exit.
//!
//!   umi-run <blob> [--base ADDR] [--mode x64|x86] [--budget N] [--trace] [--max-exits N]
//!                  [--continue-syscalls] [--host-code]
//!
//! The blob is mapped RWX at `--base` (default 0x10000000), with a 1 MiB RW stack after it. The
//! run stops at the first exit that isn't a syscall/interrupt to continue past; `--trace` prints
//! every executed instruction address (global exec hook, slow).

use umi::{reg, Engine, Exit, Mode, Prot, Vcpu};

struct Opts {
    blob: String,
    base: u64,
    mode: Mode,
    budget: Option<u64>,
    trace: bool,
    max_exits: u64,
    continue_syscalls: bool,
    host_code: bool,
}

fn parse_u64(s: &str) -> Result<u64, String> {
    let s = s.replace('_', "");
    let r = if let Some(h) = s.strip_prefix("0x") { u64::from_str_radix(h, 16) } else { s.parse() };
    r.map_err(|e| format!("bad number {s:?}: {e}"))
}

fn parse() -> Result<Opts, String> {
    let mut args = std::env::args().skip(1);
    let mut o = Opts {
        blob: String::new(),
        base: 0x1000_0000,
        mode: Mode::X64,
        budget: None,
        trace: false,
        max_exits: 1_000_000,
        continue_syscalls: false,
        host_code: false,
    };
    while let Some(a) = args.next() {
        let mut val = || args.next().ok_or(format!("{a} needs a value"));
        match a.as_str() {
            "--base" => o.base = parse_u64(&val()?)?,
            "--mode" => {
                o.mode = match val()?.as_str() {
                    "x64" => Mode::X64,
                    "x86" => Mode::X86,
                    m => return Err(format!("unknown mode {m}")),
                }
            }
            "--budget" => o.budget = Some(parse_u64(&val()?)?),
            "--max-exits" => o.max_exits = parse_u64(&val()?)?,
            "--trace" => o.trace = true,
            "--continue-syscalls" => o.continue_syscalls = true,
            "--host-code" => o.host_code = true,
            "-h" | "--help" => return Err(String::new()),
            _ if o.blob.is_empty() && !a.starts_with('-') => o.blob = a,
            _ => return Err(format!("unexpected argument {a}")),
        }
    }
    if o.blob.is_empty() {
        return Err("missing <blob>".into());
    }
    Ok(o)
}

fn dump(cpu: &Vcpu) {
    const N: [&str; 16] = ["rax", "rcx", "rdx", "rbx", "rsp", "rbp", "rsi", "rdi", "r8", "r9", "r10", "r11", "r12", "r13", "r14", "r15"];
    let s = cpu.state();
    for (i, n) in N.iter().enumerate() {
        print!("{n:>4}={:016x}{}", s.gpr[i], if i % 4 == 3 { "\n" } else { "  " });
    }
    println!(" rip={:016x}  rflags={:08x}  mode={:?}", s.rip, s.rflags, cpu.mode());
}

fn main() {
    let o = match parse() {
        Ok(o) => o,
        Err(e) => {
            if !e.is_empty() {
                eprintln!("umi-run: {e}");
            }
            eprintln!("usage: umi-run <blob> [--base ADDR] [--mode x64|x86] [--budget N] [--trace] [--max-exits N] [--continue-syscalls] [--host-code]");
            std::process::exit(2);
        }
    };
    let blob = std::fs::read(&o.blob).unwrap_or_else(|e| {
        eprintln!("umi-run: {}: {e}", o.blob);
        std::process::exit(2)
    });
    let engine = Engine::new().expect("engine");
    engine.set_host_code(o.host_code);
    let size = (blob.len() as u64 + 0xFFF) & !0xFFF;
    let stack = (o.base + size.max(0x1000) + 0x1_FFFF) & !0xFFFF; // 64 KiB aligned, one granule gap
    engine.map(o.base, size.max(0x1000), Prot::RWX).expect("map blob (address in use?)");
    engine.write(o.base, &blob).unwrap();
    engine.map(stack, 1 << 20, Prot::RW).expect("map stack");
    let mut cpu = Vcpu::new(&engine).unwrap();
    cpu.set_mode(o.mode);
    cpu.set_guest_stack(Some((stack + (1 << 20), stack, stack)));
    cpu.state_mut().rip = o.base;
    cpu.state_mut().gpr[reg::RSP] = stack + (1 << 20) - 0x100;
    cpu.set_budget(o.budget);
    cpu.set_global_exec_hook(o.trace);

    let t0 = std::time::Instant::now();
    let mut exits = 0u64;
    let code = loop {
        exits += 1;
        if exits > o.max_exits {
            println!("stopping after {} exits", o.max_exits);
            break 1;
        }
        let e = cpu.run();
        match e {
            Exit::Hook { pc } => {
                println!("{pc:#x}");
                continue;
            }
            Exit::Syscall { pc, .. } | Exit::Interrupt { pc, .. } if o.continue_syscalls => {
                println!("exit {e:?} at {pc:#x}: continuing");
                continue;
            }
            Exit::Syscall { .. } | Exit::Interrupt { .. } | Exit::BudgetExhausted | Exit::Stopped => {
                println!("exit {e:?}");
                break 0;
            }
            Exit::Fault { .. } | Exit::Unsupported { .. } | Exit::Trap { .. } | Exit::SegmentLoad { .. } | Exit::SingleStep { .. } | Exit::Block { .. } | Exit::Memory { .. } => {
                println!("exit {e:?}");
                break 1;
            }
        }
    };
    dump(&cpu);
    println!("{:?} in {:.2?}", cpu.stats, t0.elapsed());
    std::process::exit(code);
}
