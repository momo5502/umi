# End-to-end benchmark sample

Independently built and run by omp-agent at commit `9511013`, using an isolated checkout on the Windows 10.0.26300 x64 development host and Rust 1.94.0:

```sh
cargo run -p umi --release --locked --example bench
```

The command exited 0. Umi translated and executed the benchmark binary's own compiled functions through `Engine::set_host_code(true)`, on a guest stack. Hooks, budgets and stop polling were disabled. This measures the real translator, not the earlier hand-translated IBL sequences.

## Observed timings

Values are TSC cycles per workload invocation. Native and warm samples are best of five. “First call” includes translation for the workload, but reuses the same already-created engine and vCPU across rows; it is not fresh-process or engine-construction latency.

| Workload | Native | Umi warm | Warm / native | Umi first call |
|---|---:|---:|---:|---:|
| Recursive fib(27) | 1,529,980 | 2,627,872 | 1.72 | 5,459,108 |
| Sort 1,048,576 u32 values | 43,611,218 | 46,454,304 | 1.07 | 70,087,938 |
| FNV, 256 KiB scanned 16 times | 10,918,078 | 10,942,972 | 1.00 | 24,845,460 |
| Call/return kernel, 20M iterations | 68,074,602 | 117,741,890 | 1.73 | 119,804,854 |
| Four-way jump table, 20M iterations | 66,894,028 | 115,777,888 | 1.73 | 117,377,190 |

The run translated 154 blocks and 1553 guest instructions, patched 182 links, recorded 29 IBL misses and entered the dispatcher 241 times. It recorded no cache flushes, far transfers or SMC invalidations.

## Interpretation and limits

- Warm hash and sort are close to native in this sample; call-heavy and indirect-branch kernels have more overhead. This is not a universal performance bound.
- TSC cycles are not necessarily CPU core cycles. The harness uses unserialized RDTSC, does not pin CPU affinity or control frequency, and other development activity may have run concurrently. This is a smoke benchmark, not a controlled ranking.
- Sort includes resetting the input buffer in both native and Umi timed regions. At this revision, correctness compares the returned median, not the complete output array. The benchmark assertions passed, but that is not a full sorting-correctness proof.
- The hash processes 4 MiB total by repeatedly reading a 256 KiB working set, not by streaming 4 MiB of distinct data.
- No-hook warm execution does not characterize translation-heavy, syscall-heavy, fault-heavy, instrumented, SMC-heavy or multi-vCPU workloads.
- QBDI was not run by this command. Its earlier separate-process samples are in [spike-results.md](spike-results.md#qbdi-baseline); combining them with this table would not be a same-run comparison.
