# top5pick — top-5 candidate timer/selector for hipBLASLt (AnyChip #46 follow-through)

**What it is.** A standalone tool that productizes wave 4's #46 finding
(~/workspace/anychip-probes/wave4-46-results.md): timing only the first 5
candidates hipBLASLt's heuristic returns for a shape, and keeping the measured
best, recovers the true best (within 5%) on 44/47 panel shapes. A raw
index-distance window around the pick is dead; the rank window over the
heuristic's own returned candidates is the fix.

**Locations.**
- PC (working tool): `~/top5pick/` on Cory's Linux-booted PC — `top5pick.cpp`,
  built binary `top5pick`, `panel47.txt` (the validation panel),
  `recorded47.json` (G1 recorded bests), `validation.jsonl` (the tool's raw
  validation output), `scores47.json` (per-shape scoring). It sits beside the
  existing override tooling at `~/hipblaslt-override/`.
- VM mirror: `~/workspace/anychip-probes/top5pick/` — source, this README,
  `panel47.txt`, `validation-results.md`.

## What it does, per shape

1. Calls `hipblasLtMatmulAlgoGetHeuristic` requesting 16 solutions (at least
   5) under the shape's workspace allowance (default 32 MiB, the wave-4
   panel's allowance).
2. Times the heuristic pick (rank 0) and each of the top-5 returned
   candidates with the wave4_bench timing protocol (`Prob::timeAlgo`, copied
   verbatim from `wave4_bench.cpp` so numbers are comparable: warmup runs,
   a probe call to pick an iteration count targeting ~10–100 ms rounds,
   3 rounds, median per-call ms; 256 MiB timing workspace buffer).
3. Correctness-checks **both** the pick and the measured best against an
   FP64 CPU reference accumulated over the stored inputs (the house
   both-sides rule; the harness's deterministic dyadic inputs, so FP16/FP32
   read rel-L2 = 0 when correct — the known #35 dyadic caveat — and BF16
   reads ~0.001–0.002; a candidate counts correct below rel-L2 0.01).
4. Prints one JSON line per shape: pick time, per-candidate times, chosen
   candidate (rank + solution index), best-of-5 time, pick/best ratio, and
   both rel-L2 correctness figures.

The RX 9070 XT is selected **by name** (`hipGetDeviceProperties` scan for
"9070 XT"), never by assumed index. Environment: stock ROCm 7.2.4,
`TENSILE_AUTO_GSU_ALGO=1` (standing rule for 9070 grading runs; the tool
also sets it if unset).

## Build

```
/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o top5pick top5pick.cpp -lhipblaslt -lamdhip64
```

## Usage

```
TENSILE_AUTO_GSU_ALGO=1 ./top5pick --file shapes.txt [--top 5] [--want 16]
TENSILE_AUTO_GSU_ALGO=1 ./top5pick fp16 NN 4 4 65536        # single shape from args
```

Shape lines: `dtype layout M N K [wsMB]` — dtype `fp16|bf16|fp32`, layout
`NN|NT|TN|TT`, wsMB defaults to 32. `--top N` changes the window (e.g.
`--top 8` reproduces wave 4's W=8 behaviour); `--want N` changes how many
solutions are requested from the heuristic. Progress goes to stderr, JSON
results to stdout.

## Validation (Dec 31, 2026)

Run over the exact 47-shape #46 panel (extracted from PC
`~/wave4-results-g1/results.jsonl`, phase `p46` rows — mode 34, cand=16;
workspace allowance 32 MiB for every shape). Scored against the recorded
true best (best over all 16 timed candidates in the G1 rows):

- **34/47 within 5% of the recorded true best.** Correctness: **0 failures**
  — pick and chosen both FP64-clean on all 47 shapes.
- The shortfall vs wave 4's 44/47 is cross-run timing drift, not selection:
  wave 4's 44/47 was computed *within* one run's timings (recomputed from
  the G1 rows for this follow-through: W=5 → 44/47, W=8 → 46/47, exact).
  Scored across runs, 9 of the 13 misses are shapes where the tool chose
  the recorded-best solution index itself but measured that same kernel
  9–22% slower than the G1 run had (per-shape pick drift ≈ the miss ratio;
  all are short 5–123 µs kernels; median pick drift across the panel is
  1.003, so it is variance on small timings, not a systematic slowdown —
  and the G1 reference numbers are themselves single-run measurements).
- 3 misses are structural — the same 3 shapes that miss within-run in wave
  4's own accounting, where the true best sits at heuristic rank 7, 7, and
  15, outside any top-5 window: bf16 NT 512×512×4096, fp16 NN 64×64×65536,
  fp32 TN 4096×1×4096. 1 further shape (fp32 TN 512×128×4096, best at rank
  15) passed within-run on the 5% margin and failed across runs at 1.100.
- Full per-shape table: `validation-results.md` (VM mirror) and
  `~/top5pick/scores47.json` (PC).

## Integration note — what was delivered, and what was not

**Delivered: the standalone tool only.** It is a bench/CLI program you run
on shapes you care about; it does not intercept anything, and no library,
launcher, or serving stack on the box was modified.

The wrapper form — sketched, **not built**: an `LD_PRELOAD` interposer on
`hipblasLtMatmul` that, on first sight of a shape key (matmul desc +
layouts + dtype + workspace allowance), runs the heuristic, times the top-5
with this tool's protocol, caches the winning algo, and forwards every
later call for that shape with the cached algo instead of the caller's.
Estimated size: ~200–300 lines on top of a stripped version of this source
(no FP64 check in the hot path; the check belongs in a one-off audit mode).
Risks, honestly: hipBLASLt algo objects are opaque blobs whose lifetime and
handle/stream affinity an interposer must respect (copy and pin them per
handle); the first-call timing cost lands inside someone else's workload
(~5 timed candidates ≈ tens of ms per new shape); the shape-key cache
needs thread safety; and a wrong cached pick is silent unless the audit
mode is run. Moderate risk, roughly a day of work plus a validation pass
like this one before it should touch any real workload. Nothing here is
load-bearing yet — the standalone tool is the deliverable, and any
interposer work is a separate, explicitly-picked job.
