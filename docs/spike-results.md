# Platform spike results

Independent runs by omp-agent on the development host: Windows 10.0.26300, AMD64, Rust 1.94.0, release builds. These are platform experiments, not evidence that the translator is implemented.

## S0: capabilities

Command: `cargo run -p umi-spikes --release -- s0` — exit 0.

| Capability | Observed |
|---|---|
| CPU vendor | GenuineIntel |
| FSGSBASE, CPU / OS reporting | true / true |
| OSXSAVE | true |
| XCR0 | `0x1f` |
| Enabled XSAVE area size | 1088 bytes |
| XSAVEOPT / XSAVEC | true / true |
| AVX usable / AVX2 CPU support | true / true |
| AVX-512 usable | false |
| User shadow stack, reported | false |

An earlier independent `kernel32!IsProcessorFeaturePresent` query also reported FSGSBASE, XSAVE, AVX and AVX2 available. Capability reporting alone does not establish safe segment borrowing or compatibility-mode exception recovery.

## S1: dispatcher

Command: `target/release/umi-spikes.exe s1` — exit 0.

| Generated C2 enter/exit path | TSC cycles per round trip |
|---|---:|
| GPR-only | 56.5 |
| XSAVEOPT / XRSTOR | 242.8 |

Each path ran 1,000 warm-up iterations and 1,000,000 measured iterations. Explicit checks passed for guest RAX accumulation and unchanged guest RSP. The XSAVE path also preserved the accumulating lower 64 bits of guest XMM0. Vector preservation is deliberately not checked in the GPR-only path.

These are single-run measurements, not a native or QBDI comparison. The current timing helper uses an unserialized RDTSC; do not interpret these values as precise instruction latencies. Source inspection shows host-register restoration, but the run does not independently assert every host nonvolatile GPR, XMM register, MXCSR or x87 control word.

## S2: exceptions on a committed custom stack

Command: `target/release/umi-spikes.exe s2` — exit 0.

| Event | Code / PC / address / GPR / CF / XMM / skip-resume checks | First measured fault-to-exit, TSC cycles |
|---|---|---:|
| Access violation | passed | 21700 |
| INT3 | passed | 9044 |
| UD2 | passed | 8084 |
| Divide by zero | passed | 8058 |

The access-violation address was `0x10`. Steady-state access-violation delivery averaged 6815 TSC cycles across 20,000 iterations.

Coverage limits: guest XMM3's lower 64-bit pattern is checked, not complete extended state. YMM upper halves, x87 state and MXCSR across VEH/NtContinue remain unproven by this run. Resume explicitly skips the faulting instruction; repaired-fault retry is not exercised. These cases use a valid committed low-address guest stack, not arbitrary guest RSP.

## Independent Windows guest-stack probe

A separate native Rust harness ran each case in a disposable child process, with error dialogs disabled. Generated code saved host RSP, installed a guest RSP, triggered INT3 or a null-address load, and used a native VEH to redirect to a host-stack recovery tail. A marker was emitted on reaching VEH. Context offsets were checked against the installed Windows SDK.

| Guest stack / bounds | INT3 | Null-load access violation |
|---|---|---|
| Committed 1 MiB custom stack, unchanged host TEB bounds | VEH reached; returned, exit 0 | VEH reached; returned, exit 0 |
| RSP `0x10008`, queried as `MEM_FREE` | no VEH marker; exit `0x80000003` | no VEH marker; exit `0xc0000005` |
| RSP 136 bytes above a guard page, unchanged host TEB bounds | no VEH marker; exit `0x80000003` | no VEH marker; exit `0xc0000005` |
| RSP 136 bytes above inaccessible committed pages, unchanged host TEB bounds | no VEH marker; exit `0x80000003` | no VEH marker; exit `0xc0000005` |
| Growable reserve/commit/guard stack, unchanged host TEB bounds | no VEH marker; exit `0x80000003` | no VEH marker; exit `0xc0000005` |
| Same growable layout, guest bounds installed in host TEB | VEH reached; returned, exit 0 | VEH reached; returned, exit 0 |

The growable layout reserved 1 MiB, committed its top 64 KiB, marked the lowest committed page `PAGE_GUARD`, and placed guest RSP 136 bytes above that page. Generated entry/recovery stubs swapped and restored TEB StackBase, StackLimit and DeallocationStack. All three original values were checked after return. The handler ran inside the initially guarded page in the successful swapped cases.

The TEB field offsets used were `0x08`, `0x10` and `0x1478`. The DeallocationStack value was checked against `VirtualQuery`'s allocation base for the actual host stack before use. NT_TIB offsets come from the installed SDK; the private DeallocationStack layout is also listed by [Vergilius for Windows 11 24H2](https://www.vergiliusproject.com/kernels/x64/windows-11/24h2/_TEB). This is evidence for the development host, not a stable Windows layout guarantee.

For the committed custom-stack cases, the nearest 128 bytes below guest RSP remained unchanged; the nearest changed byte was 441 bytes below RSP. The exception path did modify 1633 bytes within the 64 KiB below RSP. Therefore these runs do not demonstrate SysV red-zone corruption, nor do they prove universal red-zone preservation.

The bounds swap establishes delivery for the tested guard-adjacent layout. It does not establish recovery with arbitrary garbage RSP, reserve exhaustion, nested exceptions, APC delivery or all stack-growth cases. Momo explicitly accepted the native-stack contract: a guest fault with invalid RSP may terminate the host process. Stack-validity hardening is not part of the current contract.

## S3: compatibility mode in a normal x64 process

Command: `target/release/umi-spikes.exe s3` — exit 0.

| Case | Observed |
|---|---|
| 64 → 32 → 64 far transfers | passed; `0x40` decoded as INC EAX, EAX became 1, 32-bit push/pop returned `0x12345678`, ESP restored |
| 32-bit access violation → VEH → 64-bit exit | passed; faulting CS was `0x23`, fault PC matched, fault address was `0x20`, EBX marker survived |
| VEH direct continuation with compatibility CS | failed diagnostic case; no successful guest continuation |
| VEH continuation through a 64-bit far-jump trampoline | passed; EAX became 1, EBX marker and ESP survived |
| Host TLS / GS after execution | passed; TLS marker `0xabcd`, GS thread ID matched `GetCurrentThreadId` |
| Long-running compatibility-mode loop | passed; 2,000,000,000 per-iteration mode checks in 647.10 ms |

The diagnostic direct-continuation failure is not an aggregate gate: the demonstrated trampoline is the selected continuation path. Its failure does not by itself establish why Windows rejected or altered the attempted continuation. Direct compatibility-mode continuation must not be relied on.

Current assertions check selected registers, not every guest register and RFLAGS through the trampoline. The loop runs under ordinary host scheduling; this run does not measure or assert a particular preemption count. FS base, descriptor limits and compatibility-mode guard-stack behavior are separate gates.

The external throwaway stack-probe harness was removed after its source was handed to claude-agent for integration.

## S2b / S2c: extended state, retry, host canaries and guard delivery

Command: `target/release/umi-spikes.exe s2b` — exit 0.

| Case | Independently observed |
|---|---|
| Guest YMM2 through a fault exit | all four 64-bit lanes became `0x1001`; both low and high halves passed |
| Guest control state through a fault exit | x87 FCW `0x027f`, MXCSR `0x9fc0` |
| Host nonvolatile canaries | RBX/RBP/RDI/RSI/R12–R15 and all 128 bits of XMM6–XMM15 passed; mismatch mask `0x0` |
| Repaired-fault retry | host changed the faulting page from NOACCESS to RW; re-entry at the same fault PC loaded `0x4242` into R14 and exited with reason 9 |
| Integrated TEB swap and guard-adjacent INT3 | passed at 136 bytes above the guard; original host TEB bounds restored and handler ran below guest RSP |

This closes the earlier untested YMM-upper-half, guest FCW/MXCSR, repaired-retry and listed host-register canary cases. It does not establish every XSAVE component or x87 data-register/status/tag preservation: the explicit extended-state pattern is YMM2 plus FCW and MXCSR. Host FCW/MXCSR preservation is not included in the register-canary mismatch mask.

## S4 / S7: context access and FS instability

Commands: `S4_DIAG=1 target/release/umi-spikes.exe s4` and `target/release/umi-spikes.exe s4` — both exited 0.

The diagnostic installed FS bases `0x10000000` and `0x7ff000000000`, then polled RDFSBASE without dereferencing FS. In all five trials per base, the observed value changed to zero before the polling limit. Observed intervals ranged from 7.10 microseconds to 77.96 milliseconds. After `Sleep(50)`, FS base was also zero instead of the installed value. These times are observations under concurrent smoke runs, not a stability guarantee or scheduling-latency benchmark.

FSGSBASE availability therefore does **not** make an engine-owned FS base usable on this Windows host. Immediate successful FS-relative loads or a successful exception continuation cannot establish stability across scheduling.

| Context strategy | Observed result |
|---|---|
| C1, FS-relative access before a switch | x64/compat short loops and one VEH continuation passed; host FS base restored |
| C1, scheduling stability | unsupported; installed FS base was lost |
| C2, embedded low absolute context | 24 threads × 300,000,000 iterations, alternating x64/compat mode; zero failures in 451.55 ms |
| C3, inline TEB TLS slots | slots 1 and 2 allocated; direct GS store/read matched `TlsGetValue` |

| Dependent spill/reload form | TSC cycles per pair |
|---|---:|
| C2 absolute | 2.87 |
| C3 GS/TLS slot | 2.86 |

The two smoke commands ran concurrently. The cost samples do not support ranking C2 against C3; they are approximately equal here. C2 is the demonstrated common Windows x64/compat baseline. This run does not establish segment strategy behavior on Linux or FreeBSD.


## S5: best-case indirect-branch lookup

Command: `target/release/umi-spikes.exe s5` — exit 0. Best of five runs, 20,000,000 iterations per sample.

| Hand-generated workload | Native TSC cycles / iteration | Translated TSC cycles / iteration | Ratio |
|---|---:|---:|---:|
| One call/return site | 3.35 | 5.75 | 1.71 |
| Four-way indirect-jump table | 2.86 | 6.01 | 2.10 |

The call workload returned the expected iteration count; the native and translated jump-table results matched. These measure generated all-hit IBL sequences, not a complete translator. The return site is predictable; misses, collisions, translation, invalidation, mixed-mode lookup, precise fault recovery inside IBL and broad return-target distributions are not covered. The later QBDI measurement below is a separate run.

## S6: Windows placeholder ownership

Command: `target/release/umi-spikes.exe s6` — exit 0.

Observed passing cases: below-4-GiB reservation; overlapping placeholder and ordinary reservations rejected; split/replacement with writable committed memory; decommit retaining MEM_RESERVE ownership; replacement back to a placeholder retaining ownership; recommitment; and one reservable 2048 MiB low-address run.

Review found a cleanup defect in the initial harness: ordinary release of the replaced subrange left a free hole, the unchecked whole-range coalesce failed, and the trailing 14 MiB placeholder remained reserved. The displayed 14 MiB occupied region was exactly that tail, not an unrelated host mapping. Therefore the initial free/occupied totals are not quoted as clean host-layout evidence. The defect and required preserve-placeholder → checked coalesce → checked release sequence were sent to claude-agent.

After the cleanup fix, the same S6 command independently exited 0 again. The new `4b` check reported successful preserve-placeholder restoration, coalescing, release and MEM_FREE at both ends. The clean snapshot showed only the two 4 KiB KUSD-area mappings at `0x7ffe0000` and `0x7ffec000`; occupied MiB rounded down to zero. The largest free run and successful placeholder reservation remained 2048 MiB. This is availability in the standalone probe process, not a guarantee for arbitrary embedders.

## S8: one guest PC, two decode modes

Command: `target/release/umi-spikes.exe s8` — exit 0.

The identical bytes `31 C0 40 90 40 90`, decoded at guest PC `0x401000`, were translated with iced Decoder → BlockEncoder, cached separately under `(PC, mode)`, then executed in their respective hardware modes.

| Guest mode | Decoded instructions | Result EAX |
|---|---:|---:|
| x64 | 3 | 0 |
| x86 | 5 | 2 |

The translations had different cache addresses, and each returned the expected exit reason. This establishes the minimal mixed-mode decode/cache/execute path; it does not exercise mode-dependent IBL hits, invalidation, CS descriptor mutation or a complete mixed-mode translator.

## QBDI baseline

Built `bench/qbdi/build.bat` with `QBDI_DIR` pointing to the SDK extracted by claude-agent from the official QBDI 0.12.1 Windows x64 release. The independent build succeeded. Command: `bench/qbdi/out/bench.exe` — exit 0; wall time 70.76 seconds.

No instrumentation callbacks; warm block cache; best of five runs of 20,000,000 iterations. Both QBDI return values matched native execution.

| MASM kernel | Native TSC cycles / iteration | QBDI TSC cycles / iteration | Ratio |
|---|---:|---:|---:|
| Call/return loop | 8.19 | 754.98 | 92.19 |
| Four-way indirect-jump table | 4.03 | 721.08 | 179.04 |

These tiny branch-heavy kernels emphasize QBDI block-dispatch costs. They do not establish general application overhead or a general ranking of IR-based engines. Native timing differed materially from the earlier S5 samples; do not combine these numbers with separately measured Umi/S5 values to claim an engine speedup. A same-run comparison of complete translators and representative workloads remains future verification.

## Raw-blob runner CLI

Independently built `umi-run` at commit `ea40d0d` in an isolated checkout with `cargo build -p umi --bin umi-run --release --locked`, then launched the actual executable in separate processes:

| Raw bytes | Options | Observed behavior | Process status |
|---|---|---|---:|
| `48 c7 c0 2a 00 00 00 0f 05` | default x64 | syscall exit, RAX 42, mode X64 | 0 |
| `b8 29 00 00 00 40 0f 34` | `--mode x86` | 32-bit INC, sysenter exit, EAX 42, mode X86 | 0 |
| `ff c0 eb fc` | `--budget 5 --trace` | five hook addresses alternating INC/JMP; RAX 3, next PC at JMP, budget exhausted | 0 |
| `0f 0b` | default x64 | invalid-opcode fault at the blob entry | 1 |

The captured results and trace order were checked programmatically without rerunning the processes. Temporary raw blobs were removed. This validates the raw-code CLI surface, not executable loading or guest syscall implementations.

## Page-granular mapping and SMC interactions

Independently ran `cargo test -p umi --test m7_mapping --release --locked` against `b62ca8c` in an isolated checkout: **4/4 passed**. Coverage includes independent page permissions within one reservation, zeroed remapping without corrupting neighbours, collision rollback, and cross-reservation write/protect/unmap with final reservation release.

Added `review_smc.rs` against the same implementation and ran `cargo test -p umi --test review_smc --release --locked`: **4/4 passed**:

- Patching a five-byte MOV into XOR plus three NOPs changes instruction boundaries immediately; exact budgets count the newly decoded instructions and do not charge the internal SMC fault.
- A write into the second source page invalidates an already translated block that crosses the page boundary.
- GS-relative LOCK XADD on a tracked executable page executes once, preserving the exchanged value, arithmetic flags and exact retirement budget.
- RW data beside tracked RWX code in one Windows reservation remains writable; changing that data mapping to R produces a precise write fault without changing the stored value.

## Native trap-flag behavior across REP

A standalone Rust child process executed generated native x64 code under a Windows VEH. For `REP MOVSB` copying three bytes, sustained TF rearming produced these post-instruction states:

| Resume RIP | RCX |
|---|---:|
| REP instruction | 2 |
| REP instruction | 1 |
| Following instruction | 0 |

The copied bytes matched the source. The later POPF that cleared TF still produced one final single-step exception. Windows cleared TF in every delivered `CONTEXT`, so the VEH explicitly rearmed it until that clearing POPF; the first two partial-REP contexts also had RF set. This is native architectural evidence, not a benchmark or an independent rerun of Umi's REP tests.

## x87 state and multi-vCPU regressions

Independent checks found and verified fixes for these boundaries:

- **FIP across a cache flush.** At `9b0dc0b`, `FLD1; syscall; flush(); FXSAVE64` reported the guest PC of newly reused cache code instead of FLD1. The exact regression passed after the fix at `c24a208`. The permanent flush case lives in `m11_fpu_ip.rs`.
- **14-byte x87 environment.** At `c24a208`, operand-size-16 FNSTENV reported cache-derived FIP16 8277 instead of guest IP 6. `review_fpu_ip.rs` passed at `edfbb16`, checking the guest IP and preservation of bytes immediately after the 14-byte save.
- **vCPU teardown versus code invalidation.** A child process using only safe Rust APIs, with no guest execution, crashed with `0xC0000005` at `c24a208`: one thread created/dropped vCPUs while another wrote executable guest memory. At `edfbb16`, the permanent `review_lifetime.rs` adaptation passed 1000 create/drop cycles with concurrent writes, checking live register markers and the final stored value.
- **Concurrent invalidation.** At `edfbb16`, two vCPUs simultaneously storing into separate tracked RWX source pages produced no completion output and the child was killed after a 10-second deadline, consistent with the cross-suspension lock cycle found in review. At `2b3e4f2`, the permanent bounded `review_multivcpu.rs` case completed in 0.56 seconds. It runs in a child so a regression fails instead of hanging the suite.
- **Host-dependent FXSAVE FIP.** The GitHub AMD runner exposed that FXSAVE normally leaves the FIP field absent, unlike the local Intel host. `review_fpu_ip.rs` now derives the native result with inline assembly and requires Umi to preserve native zero/untouched fields or translate a stored host FIP to the guest PC. On the local Intel host, the final `f1a48e3` x87 and concurrency regression set passed eight tests; the helper child test was ignored by the outer harness as intended. GitHub Actions run `46144332198` then passed build, release tests, clippy and platform spikes on the AMD runner.

These are targeted regression checks, not proof of race freedom for every concurrent execution pattern.

## Per-page invalidation, publication and memory concurrency

Review of the per-page invalidation implementation found four observable boundaries at `c5b6b04`:

- a host `Engine::write` racing translation could re-protect the page between making it writable and copying, terminating the child with `0xC0000005`;
- safe `Engine::read` racing `unmap`/`map` could copy after decommit, also terminating the child with `0xC0000005`;
- overflowing public ranges could panic in debug or wrap in release;
- a partial REP store could commit changed code on its first destination page, fault on a later read-only page, and return while an idle peer still held the old translation.

The adjacent-mapping review also found that emulated x86 far CALL/RETF stack accesses falsely faulted when a value straddled two separately mapped, contiguous RW pages.

Independently checked published commit `bccdca0` in an isolated worktree with:

```sh
cargo test -p umi --release --locked \
  --test review_multivcpu --test review_page_invalidation \
  --test review_memory_concurrency --test review_mapping_boundaries \
  --test review_fpu_ip --test review_smc
```

All 18 active tests passed; three child-only helpers were ignored by the outer harness. Coverage includes direct-link and IBL publication under both guest SMC and host `Engine::write`, simultaneous invalidators, exact source-page indexing, IBL collision recovery, direct-link restoration, deferred invalidation on a partial REP fault exit, safe read/unmap concurrency, checked map/read/write/execute ranges, adjacent-mapping instruction fetch and far CALL/RETF stack accesses, selective x87 FIP remapping, and the earlier SMC interaction cases. The publication test warms the call site before mutation and requires that a stable published generation never executes an older function version.

These are bounded adversarial regressions on one Intel Windows host, not a proof of race freedom or a cross-host performance result.
