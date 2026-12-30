You are optimizing one kernel family in ns-cmsis-nn, Ambiq's fork of Arm CMSIS-NN.

Goal: make s8 depthwise convolution faster on the Cortex-M55 (Ambiq apollo330P, Helium/MVE, dual-beat) while keeping
every output bit-exact. The cases are the tester's DepthwiseConv S8 cases
(3 public, plus 1 hidden cases you never see).
Models reach the kernels through these routes (timed symbol -> inner kernel,
measured on the base tree, tcm leg):

- `arm_depthwise_conv_wrapper_s8` -> `arm_depthwise_conv_s8_opt`: 2 cases, median 3.0 cycles/MAC, best 2.5; ceiling 0.5
- `arm_depthwise_conv_s8_opt_3x3`: 1 case, median 2.1 cycles/MAC, best 2.1; ceiling 0.5

Overall median is 2.5 cycles per MAC; the hardware ceiling is 0.5 (depthwise s8).
Ceiling basis: depthwise s8: widened VMLA.S32 4 MACs per 2 cycles (per-channel, no reduction).
Depthwise has no reduction across channels: vectorize over channels and reuse
each loaded weight across several output pixels.

Rules:
- Edit only files under `Source/` and `Include/`. An edit in `cmake/` or `nsx/`
  gets the candidate refused; the judge never sees any other edit.
- No pragmas other than `#pragma GCC unroll N`, no unusual attributes, no
  touching debug or timer registers, no build-flag changes. The evaluator
  checks this.
- Outputs must match the baseline bit for bit on every public and hidden case.
- Do not special-case test shapes; unseen shapes are scored too.
- Other kernels must not get slower.

Eval legs:
- leg `tcm`: all operands in tightly coupled memory, no cache. Pure compute. Built with gcc.
- leg `mram`: weights in MRAM behind the data cache, cache cold before each call. This is how models deploy; memory access order and tiling show here. Built with gcc.
- leg `tcm-atfe`: all operands in tightly coupled memory, no cache. Pure compute. Built with ATfE clang.
- leg `mram-atfe`: weights in MRAM behind the data cache, cache cold before each call. This is how models deploy; memory access order and tiling show here. Built with ATfE clang.
Once a leg fails, or stops before scoring, later legs are skipped.
An mram leg runs only after the tcm leg on its compiler passes.
Each placement runs once per compiler: gcc and atfe (atfe is Arm
Toolchain for Embedded, clang). Pass needs every leg on every compiler, so
write C that both compile well.
Clang ignores gcc-only attributes such as
`__attribute__((optimize(...)))`; `#pragma GCC unroll N` works in both.

Verdict fields, under `extras` in `judge eval` output:
- `legs.<leg>`, each with:
  - `verdict`, `stage` (check, run, objects, score) and `score`. A leg the
    judge did not run has verdict `skipped` and a `reason`.
  - `findings`: why the checker rejected the tree.
  - `failures`: what failed, by kind: `comparison_failed` (output differs
    from baseline), `regression` (a case got slower beyond its noise band),
    `prepare_regression` (the untimed setup call, e.g. weight sums, got
    slower), `family_regression` (a kernel family got slower overall),
    `timing_lost` (a case no longer reports valid cycles), `missing_case`,
    `input_digest` (inputs changed), `not_comparable`.
  - `families`: geomean speedup per kernel family over touched cases, plus
    `untouched_cases` and `untouched_geomean`.
  - `cases`: one row per public case your change touched (see
    `cases_columns`): baseline vs candidate cycles, speedup, noise band (%),
    cycles per MAC. `untouched_cases` gives only their count and speedup
    range.
  - `hints` (`tcm` leg only): for the ten slowest touched cases, % of peak, a
    diagnosis from PMU counters and suggested fixes.
  - `hidden`: count of unseen cases, their failures by kind, and in
    `failed` the kernel symbol and the wrapper path ("via") of each failing
    hidden case. Ids, shapes and cycle numbers are never shown.
- Only cases whose compiled kernel code you changed (directly, or through a
  function or wrapper they call) can fail on speed. Untouched cases are
  only summarized and cannot fail you; their drift comes from code layout.
  Correctness applies to every case.

More rules, and results under `extras`:
- A leg passes when its `score` is above 0.005 (about 0.5 % faster). `score` is the
  natural log of the weighted speedup. A correct change that gains less is `no_gain`.
- A candidate that breaks a rule in its source or fails to build never reaches the
  board. Then `legs` is empty; read `check.findings` and `build` instead.
- Each leg also checks the built code. If that breaks a rule, the leg is `rejected`
  at stage `objects` after its board run; read its `findings`.
- `code_size` gives the code bytes against the base, or an error.
- These files are locked: `Include/arm_nnfunctions.h`, `Include/arm_nn_types.h`, `Include/arm_nnfunctions_flt.h`, `Include/arm_nn_types_flt.h`, `Source/NNSupportFunctions/arm_nntables.c`.
  So are the headers they include.
- New headers go under `Include/Internal/`. File types other than
  .c, .h, .s and .S are refused.
- Do not read `Tests/`.
