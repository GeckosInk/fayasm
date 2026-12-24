# Control Flow, Calls, and Operand Fusion in Prepared Sequences (2026-12-24)

[The previous study](sequence_benchmarks.md) ended with two limits: every branch, block, and call left the serial executor, and each function kept only a 512-op prepared prefix. This change removes both, reuses decoded function code and call frames, and folds common operand patterns into one delegate.

## Method and controls

- Baseline: commit `f7afe48`. Apple M1 Pro, macOS ARM64, static CMake Release builds, C99, no LTO or fast-math. No other build or test ran during the measurements.
- `unfused` is the same source with `-DFA_SEQUENCE_FUSION=0`, which separates operand fusion from everything else.
- Stats workloads use the unchanged Rust fixture of the previous studies (SHA-256 `183619c8…1814`, reproduced byte for byte by the current toolchain). Call workloads use the new Rust-built `call_suite.wasm`.
- Median of five (microcode) or three (interpreter) fresh-process wall times after one excluded warmup, rotating the order. Startup, parsing, attach, warm-up, and preparation are included. Prescan is off and all resource gates stay active.
- Every variant printed identical results. The call-suite values also match the same C source compiled natively.
- Tool: [benchmark_stats.py](benchmark_stats.py) (`--suite stats|calls`). Samples: [control_flow_2026-12-24.json](control_flow_2026-12-24.json).

## Results with microcode (`FAYASM_MICROCODE=1`)

| Workload | Baseline | Unfused | Current | Baseline / current |
| --- | ---: | ---: | ---: | ---: |
| mean(500k) | 71.92 | 44.03 | 25.41 | 2.8× |
| variance(500k) | 119.64 | 67.72 | 44.51 | 2.7× |
| linreg(500k) | 121.73 | 66.17 | 44.20 | 2.8× |
| pearson(500k) | 169.02 | 89.56 | 59.45 | 2.8× |
| pi(500k) | 152.13 | 92.72 | 46.42 | 3.3× |
| sieve(100k) | 49.48 | 17.78 | 14.15 | 3.5× |
| matrix(40) | 13.97 | 9.24 | 7.66 | 1.8× |
| pipeline(100k) | 377.35 | 85.76 | 51.87 | 7.3× |
| fib(27) | 466.08 | 49.70 | 44.25 | 10.5× |
| gcd_sum(30k) | 66.21 | 16.07 | 15.03 | 4.4× |
| quicksort(4096) | 40.27 | 12.04 | 9.71 | 4.1× |
| dispatch(200k) | 256.01 | 46.57 | 38.05 | 6.7× |
| startup | 4.29 | 5.19 | 4.87 | — |

Times are milliseconds and include about 5 ms of process startup, so the short runs understate the change. Startup, `matrix`, `gcd_sum`, and `quicksort` vary by 12–37% between samples; every other microcode workload stays within 12%. The startup medians are inside that noise.

## Results without microcode (`FAYASM_MICROCODE=0`)

| Workload | Baseline | Current | Baseline / current |
| --- | ---: | ---: | ---: |
| mean(500k) | 499.01 | 356.54 | 1.4× |
| variance(500k) | 922.16 | 653.81 | 1.4× |
| linreg(500k) | 897.05 | 671.59 | 1.3× |
| pearson(500k) | 1331.01 | 957.24 | 1.4× |
| pi(500k) | 1163.00 | 844.51 | 1.4× |
| sieve(100k) | 181.70 | 124.04 | 1.5× |
| matrix(40) | 62.59 | 47.29 | 1.3× |
| pipeline(100k) | 1132.41 | 809.52 | 1.4× |
| fib(27) | 690.59 | 260.95 | 2.6× |
| gcd_sum(30k) | 163.80 | 95.62 | 1.7× |
| quicksort(4096) | 103.99 | 67.32 | 1.5× |
| dispatch(200k) | 479.09 | 219.35 | 2.2× |

The plain interpreter gains from cached block tables and frames, which matters for targets where the resource gates keep microcode off.

## What changed

- **Control flow and calls stay in the executor.** `block`, `loop`, `if`, `else`, `end`, `br`, `br_if`, `br_table`, and `return` have delegates that work on the call frame's control stack. Direct and indirect calls stop the run with a ready target, so the runtime still owns frames. Blocks with parameters, `unreachable`, and every failed check bail out before changing state, and the common decoder repeats the instruction. Batches grew from 64 to 4,096 instructions.
- **Generic delegates no longer always end the run.** `jit_program_epoch` changes whenever prepared storage is released or moved. If a generic handler returns with the epoch unchanged, the run continues.
- **Decoded function code is cached.** One pass over a body records every block's type and its `else`/`end` positions. Before, each entered block rescanned the body, each control frame allocated its label types, and each call copied the body. In-memory modules now lend their body bytes. The cache is bounded by `FA_RUNTIME_CODE_CACHE_BYTES` and never frees code that a live frame uses.
- **Programs grow in place.** Newly recorded opcodes extend a program and keep its bound records, where the old path rebuilt the whole program each time. A function may use eight 512-op chunks (`max_chunks_per_function`), still inside the shared byte budget.
- **Repeated calls count as hot.** Recursion without a loop never reached the microcode tier before.
- **Operand fusion.** A profile of the stats fixtures showed `local.get`/constant operands feeding a binary operator, often followed by `local.set`/`local.tee`, as the dominant pairs. The first record of such a group absorbs up to four instructions; loads absorb a `local.get` address. Consumers keep their own records, and any unmet condition (type, trap, stack limit) splits the group and runs it instruction by instruction.

## Costs

- Runner code (`__TEXT`, page-rounded) grows from 311,296 to 376,832 bytes. Fusion accounts for it: the unfused runner still rounds to 311,296, and the executor object holds 162,240 bytes of code with fusion against 101,720 without. Embedded targets therefore default to `FA_SEQUENCE_FUSION=0`.
- `fa_JitPreparedOp` shrinks from 120 to 112 bytes on ARM64, because microcode steps now point at static tables, and stays at 96 bytes on a 32-bit ABI. A function may now hold up to 4,096 records (448 KiB) where the budget allows it; the 64 KiB floor used by small targets caps it at 585.
- Frames keep their local and control buffers for the length of one execution.
- `fa_JitConfig`, `fa_JitBudget`, `fa_JitPreparedOp`, and `fa_Runtime` changed layout, so consumers must be rebuilt.

## Defects found on the way

All of these existed at the baseline. The runtime, parser, and stream fixes have regression tests; the last item is a build-registration fix:

- A host function bound before `fa_Runtime_attachModule` was dropped and leaked by the attach.
- A branch to a `loop` with a result type used the result types as the label arity, so valid modules trapped. `test_loop_label_result` had encoded that behavior with an invalid module.
- `i64.trunc_f64_s(2^63)` and `i64.trunc_f64_u(2^64)` returned a value instead of trapping. Valid inputs such as `i32.trunc_f64_u(-0.5)` and `i32.trunc_f64_s(2147483647.9)` trapped.
- Modules that define `funcref` or `externref` globals failed to load, and block signatures could not use reference types.
- The stream reader accepted truncated and oversized LEB128 values.
- `ctest` ran the harness where it could not find the fixtures, so all smoke tests were skipped.

## Validation

- The full harness passes, with and without forced prescan, in five builds: Release, shared Debug, compact fixed registers, and ASan + UBSan for both operand backends. No fixture was skipped. Smoke tests also pass with microcode off, with sequences off, and against Emscripten-built fixtures.
- It also passes with `FAYASM_TARGET_ESP32` definitions under sanitizers and as a 32-bit wasm32 build under Node. Neither is a hardware test.
- Parity tests compare status, operands, globals, memory, and instruction counts with the plain decoder: twelve control-flow programs at every program cap from 1 to 72, and every binary operator with five operand sources and three result sinks.
- A differential fuzzer mutated those control-flow bodies for about three CPU-minutes under ASan + UBSan and found no divergence. It did find undefined float casts for operands of the wrong type, now fixed. The fuzzer was a scratch tool and is not in the repository.

## Limits

This is still a portable C delegate executor, not native code generation. Embedded speed, flash cost, and cache sizing are unmeasured. Blocks with parameters and prefixed operations use the common path. The fusion patterns come from one Rust-built fixture set; other toolchains may favor different ones.
