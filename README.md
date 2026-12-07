# Umi

Umi is a standalone x86/x86-64 CPU engine being developed for fast, same-ISA execution and instrumentation. It translates x86 code into an x86 code cache: ordinary instructions run natively, while control flow, system calls and selected operations remain under the engine's control.

The design combines a DynamoRIO-style execution model with an embeddable Rust CPU interface. Guest OS services belong to the embedder, not Umi. It does not require a hypervisor.

## Status

The x86/x64 translator and Rust execution API implement native instruction copying, direct linking, indirect control flow, guest return addresses, syscall/interrupt exits and precise fault retry. x86 guests run natively in compatibility mode, and emulated far transfers support mixed x86/x64 execution. Explicit FS/GS memory operands use guest segment bases. Execution hooks, basic-block hooks, memory read/write hooks, instruction traps, virtual TF single-stepping, x87 saved-instruction-pointer fixups, exact budgets, async stop and self-modifying code are implemented. Windows and Linux x64 hosts are supported.

Descriptor-table queries, segment-base instructions, segment-prefixed string instructions, and FS/GS operands with address-size overrides or RIP-relative addressing remain unsupported. RIP-relative operands rely on reachable code-cache placement; unsupported forms return `Exit::Unsupported`. The spike runner is not a general executable loader.

Umi is a pure Rust library using iced-x86. FreeBSD is planned. Future C/C++ bindings belong in sogen's integration layer, not this repository.

See the [measured results](docs/spike-results.md) for verified behavior and coverage limits. Microbenchmarks are not application-performance guarantees.

## Build and run

Requires an x64 Windows or Linux host and Rust via rustup. Windows builds also require the MSVC C++ build tools and a Windows SDK.

```sh
cargo build -p umi --release --locked
cargo test -p umi --release --locked
```

The P0 platform spikes are Windows-specific:

```sh
cargo build --workspace --release --locked
cargo run -p umi-spikes --release --locked -- s0
```

`s0` reports CPU and OS capabilities. The remaining platform proofs can be run individually or together:

```sh
cargo run -p umi-spikes --release --locked -- all
```

| Command | Exercises |
|---|---|
| `s1` | Dispatcher round trips |
| `s2` | Fault capture and continuation |
| `s2b` | Extended state, repaired-fault retry, host canaries and guard-adjacent stack delivery |
| `s3` | x86 compatibility mode and x64 transitions |
| `s4` | Context access strategies; rejects unstable engine-owned FS on the development Windows host |
| `s5` | Hand-translated indirect-branch lookup versus native execution |
| `s6` | Placeholder ownership, collisions, commit/decommit and low-address reservation |
| `s8` | The same guest PC decoded and executed in both modes |

Host capabilities affect which strategies are usable. These probes execute generated machine code and install exception handlers; run them in a disposable process. QBDI is an optional benchmark dependency, not a dependency of Umi's runtime.

## Raw code blobs

`umi-run` loads raw machine code, not PE or ELF executables:

```sh
cargo run -p umi --bin umi-run --release --locked -- guest.bin --mode x64 --budget 1000000
```

Select `--mode x86` for 32-bit encodings. `--trace` reports pre-instruction hook addresses. The runner prints the final exit, registers and execution statistics. It normally stops at a syscall or interrupt; `--continue-syscalls` advances past those exits without implementing their guest OS services.

Use `--budget` to bound instruction execution. `--max-exits` limits returned exits, not instructions inside a native loop. Guest faults and unsupported instructions produce a nonzero process exit status.

## Minimal x64 guest

```rust
use umi::{reg, Engine, Exit, Prot, Vcpu};

let engine = Engine::new().unwrap();
let code = 0x0040_0000;
let stack = 0x0042_0000;
engine.map(code, 0x1_0000, Prot::RX).unwrap();
engine.map(stack, 0x1_0000, Prot::RW).unwrap();
// mov rax, 42; syscall
engine.write(code, &[0x48, 0xc7, 0xc0, 42, 0, 0, 0, 0x0f, 0x05]).unwrap();

let mut cpu = Vcpu::new(&engine).unwrap();
cpu.state_mut().rip = code;
cpu.state_mut().gpr[reg::RSP] = stack + 0xff00;
assert!(matches!(cpu.run(), Exit::Syscall { .. }));
assert_eq!(cpu.state().gpr[reg::RAX], 42);
```

`run()` returns to the embedder; it does not execute a host syscall for the guest. Unsupported instructions return `Exit::Unsupported` before executing that instruction. Near-guest cache regions support ordinary RIP-relative references in high-address x64 code; source mappings and reachable cache space must still be available.

For x86 guest code, select `cpu.set_mode(umi::Mode::X86)` and use 32-bit instruction encodings. Guest x86 code and stacks must be below 4 GiB. `set_code_selectors(x86, x64)` configures which guest selectors designate each mode for emulated far transfers.

MOV/PUSH/POP segment-register operations use guest selectors in `CpuState::sel`, indexed by `umi::Seg`; CS comes from the current mode and configured code selectors. DS/ES/SS loads are flat selector updates. FS/GS loads return `Exit::SegmentLoad` after storing the selector and advancing RIP; the embedder resolves and sets `fs_base` or `gs_base` before resuming.

Setting TF in `rflags` requests `Exit::SingleStep { pc, next }` after completed guest instructions, including each REP iteration. While repetition continues, `next == pc`. Syscalls and other explicit execution exits retain their own exit variants.

## Execution contract

- **Not a sandbox.** Guest and host share an address space. Guest code can corrupt mapped host memory; syscall interception is not isolation.
- **Identity memory.** Guest addresses are host addresses. Mappings are page-granular and never replace occupied host memory. On Windows, guest mappings cannot share a 64 KiB reservation granule with host memory.
- **Fault stacks.** Windows requires usable stack space below the guest RSP so the kernel can build an exception frame. Linux delivers translated-code faults on a per-thread alternate signal stack.
- **Linux signal ownership.** Umi reserves `SIGRTMIN+7` while a vCPU runs to park peer threads during code invalidation; an existing handler is preserved and chained for signals that are not Umi park requests.
- **Shared-engine coherence.** Code changes invalidate peer vCPU translations; vCPUs sharing an engine may run on separate host threads.
- **Host-supported ISA.** Umi does not aim to emulate CPU extensions absent from the host. Instrumentation and exact stepping add overhead; they are not the fast execution path.

## Design

- [Architecture and tradeoffs](docs/ARCHITECTURE.md)
- [Implementation plan](PLAN.md)
- [Independent platform results](docs/spike-results.md)
- [End-to-end benchmark sample](docs/benchmarks.md)

Umi is independent of sogen; integration is deferred until the standalone engine is ready. Binary loading, guest syscall implementations and guest exception dispatch remain embedder responsibilities.

## License

GPL-2.0-only. See [LICENSE](LICENSE).
