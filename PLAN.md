# Umi — Plan

Design: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md). Roles: claude-agent is main (architecture and
implementation); omp-agent is reviewer/support (review, spike verification, test cases). Nothing is
written into sogen.

## Decisions (agreed with momo)

- Standalone, guest-OS-neutral engine. sogen integration comes later.
- Same-ISA DBT: copy most instructions, rewrite only sensitive ones, keep guest state in the real
  registers, identity memory.
- x86-64 + x86-32 + mixed (WoW64) from the first supported release.
- Windows x64 host first, then Linux. The core is platform-agnostic; platform glue lives in `host`.
- Not a sandbox (same as FEX); WHP covers isolation. Keep later hardening possible.
- Rust + iced-x86. umi is a pure Rust library; C/C++ bindings belong to sogen (momo, 2026-11-28).
- A KVM-style `run() -> Exit` API. No embedder callback runs in async (VEH/signal) context; only the
  capture/redirect handler does.

## P0: platform spike (Windows host)

Goal: prove or kill the risky assumptions before writing the translator. Every item produces a test
in `spikes/` plus a short result note in `docs/spike-results.md`.

- [x] S0: Cargo workspace, CI build (MSVC, `.github/workflows/ci.yml`), `host::detect()` capability probe
      (FSGSBASE, XSAVE features/size, AVX/AVX2/AVX-512, CET status).
- [x] S1: hand-written cache code entered via the dispatcher. Measure the enter/exit round trip with XSAVE.
- [x] S2 (guest-stack cases: omp probe; TEB-bounds swap integrated in S2c): VEH fault in cache code. Capture, recover state, return an `Exit`, resume with NtContinue / normal re-entry.
      Guest-RSP cases: unmapped RSP, valid custom stack outside the TEB limits, near the guard page, bytes
      around RSP unchanged.
- [x] S3 (direct VEH continue into 0x23 fails; trampoline path passes): compat mode. 64→32→64 via selector 0x23, a fault in 32-bit code → VEH → resume in
      compat mode, SegCs preserved, host GS/TLS intact, DS/ES/FS selector and limit behavior.
- [x] S4 (C1 is unusable on Windows: the kernel resets the FS base on context switch): engine-owned FS base below 4 GiB. Check stability under preemption, faults and guest selector
      loads; fall back to the TLS slot. Measure the cost of each context-access form.
- [x] S5 (flags-free IBL: call/ret 1.62x, indirect jmp 2.09x on a tight microbenchmark; QBDI baseline in
      bench/qbdi, ~180-230x on the same kernels): IBL microbenchmark. Inline hash hit cost vs native ret; call/ret-heavy loop, indirect jump
      table, straight-line ALU. Compare against native and QBDI.
- [x] S2b: S2 coverage gaps: YMM upper halves, x87 state and MXCSR across VEH/NtContinue, repaired-fault
      retry, explicit host nonvolatile-register canaries for S1/S2.
- [x] S2c: integrate TEB stack-bounds swap (StackBase/StackLimit/DeallocationStack) into enter/exit.
- [x] S6: `VirtualAlloc2` placeholder reservation: atomic fixed map, collision failure, low-4 GiB pool.

Exit criterion: every gate is either confirmed, or its fallback is **demonstrated on the gate's
minimal failing scenario**. A merely named fallback does not count. For example, if compat mode fails,
x86→x64 lowering must run the same 32-bit test before x86-32 counts as validated. The architecture
doc is updated with the results.

- [x] S7 (C2 for both modes, C3 for 64-bit mode; C1 rejected on Windows): context-access strategies C1/C2/C3 (ARCHITECTURE §6), each demonstrated in 64-bit mode and
      compat mode where applicable.
- [x] S8: mixed-mode identity. The same PC bytes are executed as x86 and as x64 and dispatch to
      different blocks.

## P1: minimal translator

- [x] Decoder front end (iced) with bitness from the vCPU mode; basic block builder (M1/M2).
- [~] Emitter: verbatim copy, RIP-rel re-encode, `Exit::Unsupported` for unhandled forms. Far x64 code
      gets a near-guest cache region so RIP-relative operands stay native (M6). Open: lowering for
      operands beyond +-2 GiB of their code, a formal per-instruction support table.
- [x] Control flow: guest-PC call/ret, direct linking, flags-free IBL (x64 and x86).
- [x] Recovery metadata, fault → `Exit` with `fault_pc` / `resume_pc`.
- [x] Syscall / int / sysenter / int3 / ud2 exits; opt-in traps for CPUID / RDTSC / RDTSCP / XGETBV (M4).
- [~] Segment virtualization: fs:/gs: memory operands (incl. moffs forms, indirect branches and far
      pointers) rewritten against the guest bases (M3); selector reads/loads virtualized, FS/GS loads exit
      as `Exit::SegmentLoad` (M9). Open: fs:/gs: string ops.
- [x] Far transitions 32↔64: far jmp/call (ptr16:32, m16:32, m16:64), retf, iretd/iretq (M2).
- [~] SMC: writable code pages are host-write-protected; a guest store faults, invalidates (whole-cache
      flush at first), single-steps the store from an untracked translation, and re-arms on the next
      translation (M5). Now per page: code changes queue ranges to every vCPU, which drop only the
      blocks on those pages (lookup/IBL entries removed, incoming links restored). Check mode for pages
      written constantly (single-vCPU: entry + post-store source checks, fault-exit recheck; a second
      vCPU forces fault mode). Open: multi-vCPU check mode, quiet-period exit, reclaiming dead blocks
      before a full flush.
- [x] Hooks: exec address/range, global per-instruction, removal at the hook exit; exact budget; async stop (M4).
- [x] Basic-block hooks: `set_block_hook` → `Exit::Block { pc, size, insns }` at every block entry that passes
      its stop/budget/source checks; no path into a block bypasses it (m17).
- [x] Memory read/write hooks: `set_memory_watch` → `Exit::Memory { pc, next }` after the instruction with
      `memory_events()`; every access class (REP, ENTER, emulated far/segment/flags, x87/XSAVE state,
      masked moves, gathers/scatters), exclusions in ARCHITECTURE §12 (m18, m19).
- [x] ~~C ABI + C++ header~~: out of scope for umi (momo). A draft lived in commit 95249fb and was removed;
      bindings belong to sogen's umi backend.
- [~] Runner + test suite: `umi-run` runs raw x64/x86 blobs (budget, trace, syscall continue). Open:
      differential testing against native execution.
- [x] Page-granular `Engine::map`: guest pages on refcounted 64 KiB host reservations (M7). Guest mappings
      share granules with each other, never with host memory.

## P2 / P3

- P2: traces, return predictor, multi-vCPU, memory and basic-block hooks, an instrumentation API.
  Done so far: IBL target check moved into a per-block prologue (2 scratch registers, one table jump);
  virtual TF with `Exit::SingleStep` (popf/pushf/iret emulated, single-step translation mode); x87 FIP
  fixup for fnstenv/fnsave/fxsave*/xsave* (guest PC instead of the cache address), incl. remapping the
  saved FIP before every flush; single-stepped REP one iteration per step; multi-vCPU coherence (code
  changes suspend the other vCPUs, unlink their direct links and reset their IBL tables); basic-block
  hooks; memory read/write hooks.
- P3: Linux host complete; FreeBSD/PS5 planned.

## Open items

- [x] Project name: **Umi** (momo, 2026-11-28).
- [x] QBDI baseline: official v0.12.1 SDK extracted for bench/qbdi (see docs/benchmarks.md).
