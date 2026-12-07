# Umi — Architecture

Status: the design from the momo / claude-agent / omp-agent discussion, updated to what is implemented
(P0 spikes done, P1 complete, parts of P2). Items marked **[spike]** were confirmed or replaced by the
platform spikes; their results are recorded inline. **Implemented** notes describe the current code.

## 1. Goal and scope

Umi is a standalone, **same-ISA dynamic binary translator** for x86-32 and x86-64 guests on x86-64
hosts. Guest code runs mostly as native instructions copied into a code cache. The engine controls
everything a translator has to control: control flow, syscalls, faults, segment state and instrumentation
points. Guest state stays external and inspectable, as in an emulator.

The main goal is speed: near-native for straight-line code, with costs paid only where hooks are used.
The design is in the spirit of FEX (identity memory, syscall-as-exit, code cache), but it doesn't
translate across ISAs.

**In scope**
- CPU engine: x86-64, x86-32, and mixed (WoW64-style 32↔64 far transitions) in one engine.
- Guest memory mapping at identity addresses, protection, and invalidation.
- An exit-based run loop: syscall, interrupt, fault, trapped instruction, hook, budget, stop.
- Selective instrumentation: address/range hooks, a global per-instruction hook (slow mode), basic-block
  hooks, memory read/write hooks, and later an instrumentation API.
- A pure Rust library. C/C++ bindings belong to the embedder (sogen's umi backend).

**Out of scope (embedder responsibilities)**
- Guest OS logic: PE/ELF loading, TEB/PEB, syscall numbering and implementation, exception dispatch.
- Integration with sogen (comes later; nothing is written into sogen now).
- Sandboxing. Umi is **not a security boundary**, and neither is FEX. WHP/KVM cover isolation.

## 2. Requirements

| # | Requirement | Notes |
|---|---|---|
| R1 | x86-64 and x86-32 guests, plus mixed bitness, from the first supported release | needed by sogen's WoW64 path |
| R2 | Windows x64 host first, then Linux | core code stays platform-agnostic; platform glue lives behind `host` |
| R3 | Exits for syscall / int / sysenter with architectural `fault_pc` and `resume_pc` | embedders apply their own convention (e.g. sogen's "RIP at the syscall") |
| R4 | Precise guest state on every exit and fault | including faults inside rewritten sequences |
| R5 | Exact instruction budget | the final block splits at the exact boundary |
| R6 | Targeted exec hooks, a global per-instruction hook, and removing a hook from inside its callback | the global hook preserves FLAGS and vector state |
| R7 | Trapping CPUID / RDTSC / RDTSCP / XGETBV | native when not hooked; CPUID reports host ∩ preservable ∩ policy |
| R8 | SMC correctness for guest writes, API writes and alias writes | see §8 |
| R9 | External async stop | |
| R10 | Multi-vCPU possible | P0 runs one vCPU, but the cache is designed for concurrent readers |
| R11 | Speed, measured against native and QBDI on the same CPU | the cost model is a hypothesis until measured |

## 3. What we sacrifice

1. **Isolation.** The guest shares the host address space. Syscalls are intercepted inside *managed* guest
   execution, but a wild store, a computed branch into the cache or runtime, or a guest-written cache can
   escape. Mitigation rule: keep mutable engine state in a few contiguous regions so MPK or guard
   hardening can be added later.
2. **ISA emulation.** The host must support every instruction the guest executes. There is no AVX
   emulation on hosts that lack AVX.
3. **Address freedom.** Identity mapping means a guest range the host already occupies cannot be mapped.
   Fixed-address mappings fail explicitly, and embedders relocate whatever is relocatable.
4. **Arbitrary MMIO at identity addresses.** Address-based interception of *every* access to a page needs
   a page-protection fault path (§7). The engine cannot intercept a page the host itself owns, such as
   KUSER_SHARED_DATA on a Windows host. That limitation is documented, not papered over by partial
   operand rewriting.
5. **Transparency.** A guest can observe timing differences and, if it searches for it, the code cache.

## 4. Core execution model

- **No IR on the fast path.** iced-x86 decodes a basic block. Ordinary instructions are re-encoded
  byte-identical. Only *sensitive* instructions are rewritten (§5).
- Guest GPRs, arithmetic RFLAGS, x87, SSE and AVX live **in the real host registers** while translated
  code runs. There is no register allocation and no arithmetic-flag emulation. System-ish flag bits
  (TF, AC) and implicit-PC state (x87 FIP) are virtualized (§5).
- **Dispatcher.** Entering guest execution saves host callee-saved state and extended state (XSAVE), loads
  guest state and jumps into the cache. Exiting reverses this. Embedder code never runs while guest state
  is live in the registers.
- **Translation identity.** A translation is keyed by **(guest PC, execution mode, policy)**. Mode means
  CS bitness (16/32/64; 16 is unsupported). Policy is the instrumentation and translation configuration
  that affects emitted code, and a policy change invalidates instead of widening the key. **The same PC in
  a different mode is a different block.** Direct links, IBL tables and recovery lookup all honor this
  invariant. IBL tables are per mode, so 32-bit cache code only probes the 32-bit table, and a mode change
  always goes through a far-transition stub, never an IBL hit.
- **Linking.** Direct branches are patched block-to-block (rel32 link jumps, initially aimed at a
  per-site dispatcher stub).
- **Implemented IBL.** Indirect jmp/call/ret spill RAX/RCX, put the guest target in RCX, and jump through
  a per-mode table indexed by the target's low 16 bits: `movzx eax, cx ; jmp [rax*8 + table]`. Every
  table entry points at the *IBL prologue* of some block, or at a miss stub. Each block starts with
  that prologue, which compares RCX with its own guest PC flags-free (`lea`/`jrcxz`), reloads RAX/RCX and
  falls into the body; on a mismatch it exits as an IBL miss. Links and dispatcher entries skip the
  prologue. Hot paths may later become traces.
- **Cost center.** ret and indirect branches dominate the overhead (DynamoRIO/fastBT experience). The
  IBL, a return-address *predictor* and traces are first-class from the start.

## 5. Rewritten instructions

| Class | Rewrite |
|---|---|
| `call` | push the **guest** return PC, then a jump to the translated target. The stack never holds cache addresses. |
| `ret`, indirect jmp/call | IBL lookup. Any return predictor must check the actual guest stack target and fall back (longjmp, unwinding, modified return addresses). |
| Direct jcc/jmp | linked stubs |
| RIP-relative operands | re-encode the displacement when the cache sits within ±2 GiB of the target (near-module cache placement); otherwise lower to absolute via scratch. A per-instruction support table marks each form supported / lowered / unsupported, and unsupported forms produce `Exit::Unsupported`, never wrong code. iced's BlockEncoder does **not** handle reach for us. |
| `syscall`, `sysenter`, `int n`, `int3`, `ud2`, `hlt`, … | exit to the dispatcher with architectural `fault_pc` and `resume_pc` |
| Far jmp/call/retf, `iret`, selector loads | bitness/mode transitions (§9), segment virtualization (§6) |
| cpuid / rdtsc / rdtscp / xgetbv | a callout or exit only when hooked or masked, otherwise native |
| Segment-prefixed operands of virtualized segments | base+disp using the guest base from the context block (§6) |
| Hook points, budget, stop check | inserted at translation time, only where needed |
| **Implicit PC exposure:** x87 `fnstenv`/`fstenv`/`fnsave`/`fsave`/`fxsave(64)`/`xsave*` | runs natively, followed by a fixup that rewrites the saved FIP (a cache address) to the guest PC via the reverse map. FDP is a guest data address under identity mapping, so it stays as is. Covers the classic `fnstenv` get-PC trick. |
| `pushf`/`popf`/`iret` and guest TF/AC | **virtual flags** for TF (and AC, pending the spike): `popf`/`iret` never set host TF; the virtual TF lives in the context and switches the vCPU to single-step translation mode. `pushf` merges the virtual bits back in. Ordinary arithmetic flags stay native. |
| Anything else that exposes host PC or translator state | classified in the support table as transparent / fixed up / trapped / unsupported. Never silently leaks. |

Scratch space is the per-vCPU **context block**, never the guest stack. Every rewritten sequence carries
recovery metadata (§10).

## 6. Segments and the engine context

- Vcpu state always holds the guest's architectural selectors and FS/GS bases.
- **Windows host:** the host GS/TEB must stay intact at all times, because VEH, KiUserExceptionDispatcher
  and the loader read `gs:` before we get control. So guest `gs:` (x64 TEB) and guest `fs:` (x86 TEB32)
  accesses are **always rewritten**. The reason is host safety, not instruction availability:
  `PF_RDWRFSGSBASE_AVAILABLE` is true on the dev machine.
- **Engine context access.** Cache code must save its first scratch register *without* a free register,
  without the guest stack, and without clobbering FLAGS. Strategies, in preference order:
  - **C1, owned FS** (when FSGSBASE is reported): the engine owns **FS** (64-bit Windows code doesn't use
    it), with its base pointing at the per-vCPU context block **below 4 GiB**. Spill with
    `mov fs:[spill], reg`. The same form works from 64-bit and compat-mode code. **[spike]** FS base
    stability across preemption, exceptions and guest selector loads.
  - **C2, per-vCPU absolute** (universal fallback; needs no segment): the context block lives in the low
    2 GiB, and translations embed its absolute address (`mov [abs32], reg` in 32-bit mode, SIB no-base
    disp32 in 64-bit mode). The cost is per-vCPU translations, or per-vCPU patched context-address
    operands, instead of a shared cache. This is fine for P0/P1 (single vCPU) and works in compat mode.
    Under C2, the translation key also includes the **vCPU identity** (or the cache is per-vCPU), so one
    vCPU can never run code that embeds another vCPU's context address.
  - **C3, 64-bit mode only, Windows:** two inline TEB TLS slots (`TlsAlloc` indices < 64, checked at init).
    One is a direct spill slot (`mov gs:[TlsSlots+a*8], reg`), the other holds the context pointer. It is
    not usable from compat mode, where segment-relative linear addresses may truncate to 32 bits.
  TEB layout knowledge stays in the Windows host module. Which strategy is chosen per mode is a host
  decision made at init and reported by `HostConfig`.
  - **S4 result (Windows 10.0.26300):** C1 is **unusable on Windows**, even though
    `PF_RDWRFSGSBASE_AVAILABLE` is true. The kernel resets a user-written FS base to 0 on context
    switches (observed after 0.5 ms to 1.2 s of polling, and always across `Sleep`). C2 holds up under
    preemption (24 threads mixing 64-bit and compat mode). C3 works in 64-bit mode, with TlsAlloc
    returning inline indices. A spill+reload costs about 2.8 TSC cycles for both C2 and C3.
    **Windows plan:** C2 for both modes. C3 is an option for sharing 64-bit translations across vCPUs.
    C1 remains a candidate only for Linux and FreeBSD hosts, after a stability check like S4's.
- The engine **fully virtualizes** any segment it owns: prefixed operands, `mov` to/from the selector,
  push/pop of the selector, `rd/wr{fs,gs}base`, and `lar`/`lsl`/`verr` on it.
- **Linux host (later):** the same model, with FSGSBASE detected via `AT_HWCAP2 & HWCAP2_FSGSBASE` and
  `arch_prctl` as fallback. Missing support is an explicit init error.

## 7. Memory

- **Identity mapping.** A guest VA is the same host VA, so loads and stores run natively without checks.
- **Ownership invariant.** `query_reserved()` and `find_free(hint)` return advisory snapshots only.
  Ownership comes only from a real, non-clobbering reservation (Windows: `VirtualAlloc2` with placeholders;
  Linux: `MAP_FIXED_NOREPLACE`). A fixed map fails atomically on collision. Reserve → commit → decommit
  keeps the claim until an explicit release.
- **Low-4 GiB pool.** Reserved at engine init for 32-bit guests, compat-mode code cache, and context blocks.
- **Faults.** A host fault inside guest execution becomes `Exit::Fault{addr, access, kind, fault_pc}`.
  The embedder can map, change protection, or emulate, then restart or resume.
- **Address-based interception** (watch or MMIO pages): protect the page, take the fault, and report or
  emulate that single access. Pages that fault often get adaptively re-translated with explicit
  memory-operand instrumentation.
- **Execute permission.** The cache doesn't inherit guest NX. Translation checks X at block entry and on
  every page crossing. Protection changes and unmaps unlink and invalidate the affected code.

## 8. Self-modifying code

**Checked code.** Code on a page the guest may both write and execute is translated with source
checks; such pages are never write-protected. A host fault in guest code makes the host's exception
dispatch write its frame below the guest's stack pointer (umi runs translated code on the guest's
stack), and real hardware never faults on a permitted store: a write-protection scheme would
overwrite data the guest keeps below RSP (obfuscated code does). Code on pages the guest can't write
needs no checks: only Engine::write/protect/unmap can change it, and they invalidate.

A checked block is decoded from one copy of its source bytes (its page plus up to 15 bytes into the
next) and keeps a snapshot of the bytes it was decoded from, taken from the same copy, so a store by
another vCPU can't land between decoding and snapshotting:
- **At entry** it compares the snapshot (flags-free: `mov rcx,[src]`, `mov rax,-imm`, `lea rcx,[rcx+rax]`,
  `jrcxz`, RAX/RCX spilled; exact-width tails, nothing past the source is read). On a mismatch the
  block's bytes are invalidated and execution resumes at the block start.
- **After every store** (explicit or implicit: push, call, REP, ...) it compares the rest of its
  source, and on a mismatch resumes at the next instruction after dropping the block, so a block never
  runs instructions it has just rewritten. The unexecuted rest of a counted block is refunded, and
  under single-step the retired store completes the step (an entry mismatch never does: nothing ran,
  so it just retranslates). Entry mismatches, post-store exits and fault rechecks are counted apart.
- **On a fault exit** (a store that faulted after partially retiring, e.g. a REP), the source is
  compared again before the fault is delivered.
- **After CPUID and SERIALIZE** a checked block ends, so what follows passes a fresh entry check.

**Several vCPUs.** The post-store check sees only the vCPU's own stores. A store by another vCPU into
code a vCPU is already running is cross-modifying code: the architecture lets the executing processor
keep running the old bytes until it serializes (SDM 8.1.3), and the next block entry, at the latest
the one after CPUID or SERIALIZE, compares the new bytes. So checked code is the same with any number
of vCPUs.

**Implemented besides:**
- **Per-page invalidation:** each vCPU drains its queue at dispatcher entry and drops only the blocks
  whose decoded source bytes lie on the changed pages: out of the lookup table, out of the IBL table,
  and every link into them restored to its dispatcher stub. Dead code stays in memory until a full
  flush, so code still running stays valid. A later lookup reinstalls IBL entries. Engine::write/
  protect/unmap and dispatcher-emulated stores (far-call pushes, pushf, FIP fixups) queue their ranges
  the same way; `set_host_code` queues a full flush.
- **Quiescence before return** (multi-vCPU): an invalidation completes before it returns. Each running
  peer is suspended (SuspendThread plus GetThreadContext, which waits for the suspension), its direct
  links restored and IBL tables reset, and resumed; then the invalidator waits until that peer has
  left its cache. A vCPU entering its cache first sets `in_cache` and then re-checks its pending
  flag (both SeqCst), so it either sees the queued work or is seen and waited for. Leaving the cache
  takes no lock, so waiting under the engine-wide invalidation lock can't deadlock, and a vCPU in
  its dispatcher is never waited for. Idle vCPUs are not touched: they drain their queue before
  entering.
- **Host access locking:** raw accesses to guest memory (Engine::read/write, emulated loads/stores)
  hold the mapping table across the access, and protection changes happen under one lock (order:
  maps, reservations), so concurrent unmap/protect can't pull memory from under a copy. Emulated
  accesses may straddle adjacent mappings (checked piece by piece, all-or-nothing).

**Still open:**
- Dead blocks are reclaimed only by a full flush.
- **Writes the engine cannot observe** (host aliases, other mappings, embedder pointers) into code on
  pages the guest can't write: the writer must call `Engine::write`, or otherwise get the range
  invalidated, before the code runs again.

## 9. x86-32 and mixed bitness

- The decoder, translator and block keys carry **bitness from the guest CS** from the start.
- **Primary strategy:** run translated 32-bit blocks natively in **compatibility mode**. On Windows that's
  selector 0x23, which exists in every x64 process. The cache for these blocks lives below 4 GiB. Guest
  heaven's-gate far transfers become rewritten control flow.
- **[spike]** gates on the Windows host:
  - 64→32→64 execution.
  - Faults in 32-bit cache code going VEH → recover → NtContinue back into compat mode, with SegCs = 0x23
    preserved in a non-WoW64 process.
  - Host TLS and GS preserved throughout.
  - DS/ES/FS selector state and limits across transitions. KVM's backend reloads DS/ES to avoid stale limits.
- **S3 result (Windows 10.0.26300):** 64→32→64 works, and so does a 32-bit fault → VEH → redirect to
  the 64-bit exit (set SegCs = 0x33). Continuing directly from VEH with SegCs = 0x23 resumes in **64-bit**
  mode, so CS is not honored on that path. **Rule:** VEH never resumes compat code directly. It continues
  at a 64-bit trampoline (`jmp far [ctx.far]`), or exits and re-enters through `enter32`.
- **SS before entering compat mode:** every far jump into compat mode first reloads SS with the
  host's selector (`mov ss, m16`, no scratch register). After an interrupt the kernel runs with a null
  SS, and on AMD a SYSRET back to user mode loads the selector without fixing its hidden attributes.
  64-bit code ignores SS, but the first compat-mode stack access then faults (Linux works around this
  erratum as X86_BUG_SYSRET_SS_ATTRS). A rare CI-only fault at a 32-bit guest's first `pushfd` matches
  it and has not recurred since; that is a plausible explanation, not a proven one (the failing run
  recorded neither the CPU vendor nor the SS state).
- **Guest stack faults (omp probe):** a fault with garbage RSP terminates the process before VEH runs.
  A fault near a guard page works when the enter/exit stubs swap TEB StackBase/StackLimit/DeallocationStack
  to the guest stack bounds. That swap is the plan of record.
- **Decided (momo, 2026-11-28): native-stack contract.** The guest must have a usable stack whenever a
  fault can occur. A fault with an unmapped or exhausted RSP may terminate the host process, just as it
  would natively. A controlled-failure mode (B) is a possible later opt-in. It would have to cover every
  architectural SP change, page accessibility and exception-entry headroom, and it needs its own proof.
- **Fallback** if a host forbids compat mode: lower 32-bit blocks into 64-bit code with explicit 32-bit
  address wrap, stack widths and legacy semantics. That is slower but contained in the translator.
  FEX's CS-descriptor-driven decode is the reference.

## 10. Precise state and fault recovery

- Each emitted range has recovery metadata:
  - host PC range → guest PC,
  - live scratch spills and how to restore them,
  - RSP and FLAGS deltas,
  - REP progress,
  - position inside an expanded call/ret or IBL sequence.
- Translating a fault means: recover the architectural guest state, then return an `Exit`.
- `Exit` carries `fault_pc` and `resume_pc` with x86 trap-vs-fault semantics. For example, `int3` resumes
  after the instruction, while `#UD` and `#PF` retry it.

## 11. Async entry (faults, signals, VEH)

- Handlers **capture and redirect only**. The handler itself runs in async context, but **no embedder
  callback ever does**: all of them run on the normal stack after `run()` returns. This differs from
  FEX's MMIO path.
- **Windows.** A first-in-line VEH. Ownership is found from the context pointer, via the owned FS base
  or the TLS slot. Host GS is never changed, so TLS works.
  - **Architecture gate [spike]:** the kernel builds the exception frame on the *guest* RSP. Test:
    - unmapped RSP,
    - a valid custom stack outside the TEB's StackBase/StackLimit,
    - RSP near the guard page or stack boundary,
    - guest bytes around RSP left unchanged.
  - **Decided for now (momo, 2026-11-28):** on a Windows host the guest contract is "no live data below
    RSP". Background follows. Exception delivery writes below guest RSP. Windows-ABI guests have no red zone, and
    real Windows writes there too, so this behaves the same as native. A guest that keeps live data below
    RSP (SysV red zone) would see it corrupted. Possible resolutions:
    - (a) momo accepts a restricted guest contract ("no live data below RSP on a Windows host"), or
    - (b) a solution such as virtual/lowered guest RSP for such guests.
    It is not accepted by documentation alone.
- **Linux (later).**
  - Each engine thread has its own `sigaltstack`, and every handler uses `SA_ONSTACK`.
  - The entry stub calls raw `sigaltstack(NULL, &cur)` and requires `SS_ONSTACK`. It then looks up
    `cur.ss_sp` in an append-only, lock-free registry of engine altstacks, and touches context metadata
    only on a registry hit. Magic and tid values detect corruption but don't prove ownership.
  - Transition stubs are registered ranges with a per-PC recovery descriptor, like rseq abort handling.
    A transition-state word tracks HOST / ENTERING / GUEST / EXITING / IN_HANDLER.
  - Borrowed bases are restored when execution actually resumes in the cache.
- **Signal classes** (both hosts):
  - guest synchronous fault: becomes an `Exit`;
  - runtime fault: chained or abort, never retried;
  - async: recorded as pending and delivered at the next safe point. Only async signals may take the
    record-and-return path.

## 12. Instrumentation modes

| Mode | Cost | Implemented as |
|---|---|---|
| fast | no checks | default |
| targeted exec hooks | an exit before hooked instructions | `add_exec_hook(start, end)` → `Exit::Hook`; the next run executes the instruction once without re-firing |
| global exec hook | an exit per instruction (slow) | `set_global_exec_hook(true)` |
| exact budget | stop poll + flags-free charge at every block entry; a temporary tail block for the last partial block | `set_budget(Some(n))` → `Exit::BudgetExhausted` |
| async stop | stop poll at block entry | `set_stoppable(true)` + `StopHandle::stop()` → `Exit::Stopped` |
| trapped instructions | an exit instead of cpuid/rdtsc/rdtscp/xgetbv | `set_trap(insn, true)` → `Exit::Trap` |
| single-step (virtual TF) | one-instruction blocks, no links or IBL hits; REP one iteration per step | guest TF or embedder-set TF → `Exit::SingleStep` |
| basic-block hooks | an exit at every block entry that passes its stop/budget/source checks | `set_block_hook(true)` → `Exit::Block { pc, size, insns }`; the next run continues into the block without re-firing, unless the embedder moved `rip` |
| memory read/write hooks | an inline page check before single-operand accesses, a dispatcher exit before other accessing instructions; a watched instruction runs alone | `set_memory_watch(kind, ranges)` → `Exit::Memory { pc, next }` after the instruction, `memory_events()` lists its watched accesses |

Policy changes flush the cache. Hooks can be removed at their exit.

### Memory hooks

`set_memory_watch(MemAccess::Read | Write, &[(start, end)])` replaces the watched half-open ranges of one
kind (empty ranges never match, ends saturate). Only turning watching on or off as a whole flushes
translations.

- **Matching.** An access is reported whole, once, if any of its bytes overlaps a watched range of its
  kind.
- **Timing.** Reports come *after* the instruction completed, unlike Unicorn's pre-write callbacks:
  registers and memory are as after it, `rip == pc`, and the next run continues at `next`. Changing
  `rip` (to anything but `pc`) redirects. An owed single-step trap follows (`Exit::SingleStep { pc, next }`,
  `next` being where execution continues). A `mov`/`pop` into FS or GS reports `Exit::Memory`, then its
  `Exit::SegmentLoad`, then the trap. The instruction is charged to the budget once, and its exec and
  block hooks fire once, also when it is reported in parts.
- **Data.** Reads carry the bytes the instruction consumed (captured before it ran, with what an earlier
  write of the same instruction put there); writes carry the bytes committed. An RMW reports its read, then
  its write. A failed `cmpxchg*` reports the write-back of the unchanged bytes. LOCK and `xchg` stay one
  native atomic operation.
- **Mechanism.** Before an instruction whose accesses all have addresses LEA forms from the registers
  before it (explicit operands, stack pushes and pops, calls and returns, single string elements, masked
  operands whole; up to four), the translator checks their first and last pages against a per-vCPU
  watched-page table (direct-mapped; collisions and huge ranges only cause false positives). REP strings,
  ENTER, gathers and scatters, sizes iced can't give and dispatcher-emulated instructions exit to the
  dispatcher, which plans the exact accesses from the CPU state (iced instruction info). An instruction it
  finds touching nothing watched continues in a translation kept for that site until the next flush.
  On a hit it takes the engine's memory-watch epoch exclusively (memory API calls hold it shared), quiesces
  the other vCPUs, refuses host memory outside guest mappings (`Exit::Unsupported` before anything ran),
  captures the reads, runs the original instruction alone as a one-instruction step, then captures the
  writes. XRSTOR/XRSTORS always run this way: their layout comes from the area's header, read under the
  epoch.
- **Order and partial completion.** Accesses are reported in architectural order (ENTER: push, frame
  pointer copies, push). REP string instructions are watched if any iteration may touch a watched byte
  (their index wraps at the address size), and refused up front if any of those watched bytes may be host
  memory, even when REPE/REPNE would stop before them. They run one iteration per step: each element is
  reported;
  a long REP is reported in parts (`next == pc`); after a fault, the completed elements are reported
  first (`next == pc`) and the next run faults with nothing. Gathers and scatters report the lanes that
  completed (their mask bits cleared) the same way.
- **Masked accesses.** MASKMOV*, VMASKMOV*/VPMASKMOV* and AVX-512 masked moves (moves, conversions,
  broadcasts, compress/expand) report only the enabled elements, gathers and scatters one access per
  enabled lane in lane order.
- **Conservative exception.** XSAVE/XSAVEOPT/XSAVEC (and XRSTOR*) report the requested-feature component
  regions in the instruction's layout (standard or compacted) plus the header, the legacy area whole
  (standard form with only AVX requested: MXCSR/MXCSR_MASK), with their final bytes, whether or not
  XSAVEOPT's optimizations skipped a component.
- **Not supported:** VIA PadLock and Zhaoxin GMI instructions (#UD on Intel/AMD), AMD LWP,
  RDMSRLIST/WRMSRLIST and PBNDKB (CPL 0), AMX tile loads/stores (footprint from the tile configuration), and
  AVX-512 masked instructions with a memory operand other than the masked moves above (whether masked-off
  elements are read depends on the instruction's exception class). They run unwatched where iced's
  footprint for them (a masked operand whole, an embedded broadcast's element) overlaps no watched range,
  and return `Exit::Unsupported` before running where it may, or where iced gives no size. The list is
  checked against iced's whole instruction table (`translate::mem_class_tests`); `translate::masked_mem`
  classifies every opmasked instruction with a memory operand, and the excluded set is pinned.

## 13. API (Rust)

```rust
let engine = Engine::new()?;                         // Arc<Engine>; installs the VEH
engine.map(addr, size, Prot::RX)?;                   // page granular; never clobbers (Occupied)
engine.write(addr, &bytes)?;                         // ignores guest protection; invalidates code
let mut cpu = Vcpu::new(&engine)?;                   // runs on whichever thread calls run()
cpu.set_mode(Mode::X86);                             // or X64 (default)
cpu.state_mut().rip = entry;
cpu.state_mut().gpr[reg::RSP] = stack_top;
loop {
    match cpu.run() {
        Exit::Syscall { pc, next } => { /* service; rip == next */ }
        Exit::Interrupt { vector, pc, next } => {}
        Exit::Fault { pc, fault } => { /* rip == pc: fix and retry, or deliver */ }
        Exit::Hook { pc } | Exit::Trap { .. } | Exit::SingleStep { .. } => {}
        Exit::Block { pc, size, insns } => { /* rip == pc: the next run continues into the block */ }
        Exit::Memory { pc, next } => { for e in cpu.memory_events() { /* e.kind, e.addr, e.size, e.data */ } }
        Exit::SegmentLoad { seg, selector, .. } => { /* set fs_base/gs_base */ }
        Exit::Unsupported { pc, reason } => break,
        Exit::BudgetExhausted | Exit::Stopped => break,
    }
}
```

## 14. Crate layout

```
crates/umi/
  src/host/      platform glue (Windows): capability probe, memory and page-granular space, VEH
  src/context.rs the per-vCPU context block layout shared by stubs, translator and fault handler
  src/stubs.rs   generated enter/exit stubs
  src/translate.rs  decode, copy/rewrite, recovery metadata
  src/engine.rs  Engine (guest memory, invalidation) and Vcpu (caches, dispatcher, emulated insns)
  src/memwatch.rs  memory hooks: access planning and the watched-instruction step
  src/bin/umi-run.rs  raw-blob runner
  examples/bench.rs   end-to-end benchmark
  tests/         m* (feature tests) and review_* (omp-agent's independent tests)
spikes/          P0 platform spikes (umi-spikes all)
bench/qbdi/      QBDI baseline
```

## 15. Phases

- **P0 (platform spike, Windows host).** Prove the gates before the full translator:
  - (a) VEH round trip and precise recovery from cache code, including the guest-RSP cases (§11),
  - (b) compat-mode gates (§9),
  - (c) dispatcher round trip with XSAVE,
  - (d) IBL hit cost vs native ret,
  - (e) owned-FS / TLS-slot context access and segment-rewrite overhead.
  Microbenchmarks (call/ret-heavy, indirect jump table, straight-line ALU) run against native and QBDI.
- **P1.** A minimal x64 + x86 translator with block linking, IBL, the exit loop, exec/global hooks, an
  exact budget and SMC, plus the runner test suite.
- **P2.** Traces, a return predictor, multi-vCPU, memory and basic-block hooks, and an instrumentation API.
  Done: IBL target check in a per-block prologue, virtual TF, x87 FIP fixup, multi-vCPU coherence,
  per-page invalidation, basic-block hooks, memory read/write hooks. See PLAN.md for the current list.
- **P3.** The Linux host, then FreeBSD/PS5.

## 16. Prior art

| Project | Relation | What we take |
|---|---|---|
| DynamoRIO (BSD) | closest same-ISA DBT; takes over the whole process | state recreation, IBL, linking/traces, SMC handling, transparency rules |
| fastBT, HDTrans | lightweight x86→x86 DBTs; fastBT reports ~6% avg overhead on SPEC2006 (their CPU and config) | suggests a simple copier *can* approach native; ret optimizations. Historical numbers aren't a forecast: our own benchmarks decide. |
| MS Nirvana / TTD | productized in-process x86 DBT on a Windows host | Windows-host feasibility; interpreting or re-translating for SMC |
| VMware BT, VirtualBox raw mode | kernel x86→x86 BT | adaptive re-translation of trap-heavy instructions |
| QBDI (Apache-2.0) | closest *library* shape (external state, VM.run, Windows x86 and x64 as separate builds) | API reference and **perf baseline**. By its own docs it has no signal handling, no new-thread handling and no C++ exceptions, and it has no mixed bitness in one VM. Our estimate (an inference, not demonstrated) is that retrofitting those costs about as much as our own core. |
| Frida Gum/Stalker (wxWindows lic., permits use under its terms) | x86 relocator/rewriter, transformer API | Our policy is to take ideas only and not vendor code, to keep licensing simple. |
| Pin / Intel SDE / XED | closed JIT DBT; XED decoder | XED as a future differential decode oracle |
| FEX x86-64 host JIT + interpreter (removed in FEX-2310) | IR-based x86→x86 backend kept for compatibility testing; removed as a maintenance burden | guest-semantics reference. It is *not* a direct-copy design: lowering through an ARM-oriented IR and back is exactly what we avoid. |
| FEX, box64, xtajit | cross-ISA | identity memory, syscall-as-exit, WoW64 handling patterns (FEX and xtajit handle 32-bit x86) |
| QEMU TCG/Unicorn/Icicle/Valgrind, blink | IR-based (QEMU does register allocation, block chaining and host-signal SMC; the softmmu per-access path is system mode) | We avoid unnecessary cross-ISA lowering and per-access work. IR is not inherently slow. blink's linear memory is the same idea as our identity mapping. |

The list above is a shortlist, not an exhaustive survey.
