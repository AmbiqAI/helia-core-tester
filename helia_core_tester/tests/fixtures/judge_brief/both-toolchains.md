You are optimizing one kernel family in ns-cmsis-nn, Ambiq's fork of Arm CMSIS-NN.
Your working directory is an ns-cmsis-nn checkout at v7.40.0 (git tag `base`).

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
- Edit only files under `Source/` and `Include/`. Edits elsewhere are rejected.
- No pragmas other than `#pragma GCC unroll N`, no unusual attributes, no
  touching debug or timer registers, no build-flag changes. The evaluator
  checks this.
- Outputs must match the baseline bit for bit on every public and hidden case.
- Do not special-case test shapes; unseen shapes are scored too.
- Other kernels must not get slower.

How to evaluate: run exactly `/w/bin/submit` (no arguments),
in the foreground, with the Bash tool timeout set to 600000 ms. Do not run it
in the background or redirect its output.
It checks and builds your current tree, then runs it on the board once per
leg (a few minutes in total):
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
Submit judges a copy of the tree taken when it starts; later edits wait
for the next submit. A tree that fails the check or build is rejected
before the board and costs no eval. A busy or failing board is reported as
`error` with a note and costs no eval; submit again. A run that faults or
hangs on the board is an `error` that does cost an eval.

Before spending an eval, run `/w/bin/check` (no arguments,
foreground, Bash timeout 600000 ms). It costs no eval and no board time
(about 30 s): it applies the evaluator's source rules, compiles your tree
for the Cortex-M55 and reports `check.findings`, `build` (compiler errors and
warnings) and `code_size`, each keyed by compiler.

To see the machine code your C compiles to, run
`/w/bin/disasm <function_name>` after `check`. It prints that
function's disassembly from the `check` build (Cortex-M55, the same flags the
evaluator uses). Costs no eval. Use it to confirm the compiler emits the
MVE instructions, unrolling and register use you intended.
Add `--toolchain gcc|atfe` to pick the build (default gcc),
e.g. `/w/bin/disasm <function_name> --toolchain atfe`; clang code
prints in llvm-objdump syntax.

`submit` prints one JSON verdict and saves the same text to
`/w/agent-results/NNN.json` (NNN = eval number), which you
may Read if the printed output was cut:
- `verdict`: overall result, pass only if every leg passes. One of pass, fail,
  rejected, refused, no_gain, error.
- `evals_left`: you have 12 evaluations in total. Use them carefully.
- `note`: present when the eval was not charged, and why.
- `next`: after a pass, and in the size phase after any charged eval once
  something passed: the phase, its eval count, and the fastest pass so
  far as speedup at code bytes added, per compiler (gcc / atfe).
  In the size phase it also names the smallest pass.
- `code_size`: kernel library code bytes vs base, total and per changed
  object file, or an error when nothing was built.
  Keyed by compiler; `toolchains` gives each compiler's geomean speedup
  over its legs and its code bytes added.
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

Besides speed, weigh these, where they apply:
- Code size. Flash is scarce on these chips. Prefer the smallest change that
  gets the gain: no per-shape copies of a kernel, no unrolling beyond what
  pays off, share helpers. Report bytes added per % speedup for each compiler.
  Size never fails an eval; in the size phase it is your main target.
- Memory and caching. Think about where each operand lives and how often it
  is read: reuse each loaded weight across several output pixels and each
  loaded input across several channels, keep loads contiguous, and avoid
  re-reading weights per pixel. The hints report L1D refills and memory
  stalls.
- Tiling. Block loops over output channels and pixels so the working set
  fits the 8 MVE vector registers and the cache, and finish tails with
  predication rather than scalar loops.
Say in your summary which of these you applied, and why the others did not
apply.

Work plan:
1. Run `check`, then use `disasm` on the inner kernels of the slowest routes
   above to see where cycles go (loads, MAC chains, stalls). Read the hints
   from your first `submit` for the slowest cases.
2. Improve the routes that carry the most cycles first, with focused changes.
3. Make one focused change at a time, run `check` (and `disasm` where
   useful), reason about correctness (rounding, saturation, tails, odd
   channel counts, padding) before submitting.
4. If a change fails or gives no gain, undo it or fix it before stacking more.
5. Chase speed first, then shrink code; see "Two phases" below. Stop
   when evals run out, or in the size phase when no plausible cut remains.

Two phases (of your 12 evals, the last 4 are for size):
- Speed phase, while `evals_left` is above 4: keep chasing speed
  after a pass. A first pass is rarely the best one; a bolder rewrite
  later can beat it by a wide margin. Keep the fastest pass as your
  reference, note what it changed so you can restore it, and build on it
  or try a new approach. Switch to size early only if you have no
  plausible speed idea left, and say so.
- Size phase, once `evals_left` is 4 or less: if something passed,
  start from the fastest pass and cut code size while every leg still
  passes: share helpers, merge specialized loops, unroll less, drop dead or
  duplicated paths, and delete functions nothing calls any more. A change
  that is both smaller and faster is welcome. If nothing passed yet, keep
  working toward a pass.
- Run `check` on each cut and compare `code_size` per compiler
  (gcc and atfe); a cut that shrinks one compiler may grow the other.
- With each cut, state the bytes saved per compiler and the
  speed lost per leg, both vs the reference.
- Never trade correctness for size.
- Do not stop early while evals and a plausible cut remain. The user
  picks among your passing evals by speed and size, so each smaller pass
  is a real option even when it is a bit slower.

When you stop, leave the passing version you recommend in the tree (or the
starting tree if nothing passed) and write a short summary: what you
changed, why, the verdicts you got per eval, and for each passing eval its
speedup and bytes added per compiler.
