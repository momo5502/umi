# Umi

Umi is a standalone x86/x86-64 CPU engine being developed for fast, same-ISA execution and instrumentation. It translates x86 code into an x86 code cache: ordinary instructions run natively, while control flow, system calls and selected operations remain under the engine's control.

The design combines a DynamoRIO-style execution model with an embeddable CPU interface. Guest OS services belong to the embedder, not Umi. It does not require a hypervisor.

## Status

The Windows x64 platform proofs are implemented. They exercise x86-32 and x86-64 execution in the same process, mode transitions, exception capture and retry, register preservation, indirect-branch lookup and identity-memory reservations. The reusable translator and public execution API are **in progress (P1 M1)**; the spike runner is not a general executable loader.

Windows x64 is the first host target. Linux and FreeBSD are planned. Rust and iced-x86 provide the implementation foundation; a C ABI and C++ interface are planned.

See the [measured results](docs/spike-results.md) for verified behavior and coverage limits. Microbenchmarks are not application-performance guarantees.

## Build and run

Requires an x64 Windows host, Rust via rustup, and the MSVC C++ build tools with a Windows SDK. `rust-toolchain.toml` pins the Rust version.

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

## Execution contract

- **Not a sandbox.** Guest and host share an address space. Guest code can corrupt mapped host memory; syscall interception is not isolation.
- **Identity memory.** Guest addresses are host addresses. Occupied host mappings cannot be replaced; fixed guest mappings may fail.
- **Native stack contract on Windows.** The guest needs a usable stack. A fault with an invalid guest stack pointer can terminate the entire host process before Umi receives the exception. Guest code must not rely on live data below its stack pointer.
- **Host-supported ISA.** Umi does not aim to emulate CPU extensions absent from the host. Instrumentation and exact stepping add overhead; they are not the fast execution path.

## Design

- [Architecture and tradeoffs](docs/ARCHITECTURE.md)
- [Implementation plan](PLAN.md)
- [Independent platform results](docs/spike-results.md)

Umi is independent of sogen; integration is deferred until the standalone engine is ready. Binary loading, guest syscall implementations and guest exception dispatch remain embedder responsibilities.

## License

GPL-2.0-only. See [LICENSE](LICENSE).
