# AnyChip wave-2 — FULL VERIFICATION (Dec 31, 2026)

Cory's order: verify everything fully before anything is posted. Method:
try to kill each claim. Every claim was re-run on three stacks, with
correctness checks the original jobs did not have.

**Stacks** (all on the RX 9070 XT, gfx1201, `TENSILE_AUTO_GSU_ALGO=1`):
- **system** — stock ROCm 7.2.4, prefix `/opt/rocm`
- **base2** — merge-base build `install-base2`, base commit
  256442788467a5c1e47631e47631e5e38c4dd94b0c8e2c
- **pr2** — PR #16616 head build `install-pr2`, head
  efb03a141f2d0fa631d52e9afa0e7ea30655e3c9

**Harness:** `wave2_bench_v.cpp` (copy of `wave2_bench.cpp` + modes `chk` =
run one named solution vs an FP64 CPU reference of the stored inputs,
`tm` = time the pick under a given workspace allowance, `35r` = error
ladder with random inputs) driven by `run_wave2_verify.py`. VM masters in
`~/workspace/nt-validation/packet/`. Raw JSONL + `environment.txt`
(stack prefix, GPU, env vars, job ids, timestamps) kept on the PC in
`~/rocm-pr16616-nt-validation-20261230/wave2v-results-<stack>-<ts>/`,
`wave2v-results-pr2-20261231-110840/`, `wave2v-results-pr2-35r2-20261231-112024/`,
`wave2b-results-20261231-115402/`, `wave2d-results-20261231-115512/`.
Nothing was cleaned up.

---

## #34 Worst-pick hunt — **CONFIRMED on all three stacks**

All 11 offenders re-timed on system, base2, and pr2, and **both** the pick
and the best candidate were checked against an FP64 CPU reference on every
shape on every stack.

- Every offender's ratio reproduced on every stack. Headlines:
  FP16 NN 4×4×65536 — original 17.28× → system 17.10×, base2 17.02×, pr2 17.06×.
  BF16 NN 4×4×65536 — original 17.15× → system 16.86×, base2 17.09×, pr2 16.97×.
  BF16 NN 4×4×16384 — original 8.69×, reproduced on all three stacks.
  Worst deviation anywhere in the 11×3 grid: ~13% (at BF16 NN
  1024×1024×16384, where two near-equal candidates swap the "best" slot —
  best index 4405 on system/base2/Job A, 4406 on pr2; ratio unaffected).
- Correctness: **no fast-but-wrong candidate anywhere.** For every BF16
  offender, pick and best produced *identical* rel-L2 vs the FP64 reference
  (0.0015–0.0025, normal BF16 rounding). FP16 pairs read exactly 0 — the
  harness's dyadic test inputs accumulate exactly in FP16; that is a
  property of the inputs, and it applies equally to pick and best, so the
  comparison is fair.
- The misses are therefore pure picker cost, present in stock 7.2.4, in the
  merge-base, and in the PR build alike. The PR does not fix them (it was
  never aimed at these shapes) and does not cause them.

## #37 Workspace pick flips — **CONFIRMED, with costs; one base2 exception**

Picks re-recorded at workspace {0, 4, 32, 256} MiB on all three stacks for
all 13 flip shapes; both flipped solutions timed (`tm` mode).

- system and pr2: **13/13 flips, identical indices.**
- base2: **12/13.** Exception: FP16 TN 16×2×1048576 does not flip on
  merge-base — pick is 10525 at every workspace (the old bad pick; the
  ≥4 MiB alternative does not exist in that library).
- Flip costs (the workspace-0 pick is the slow one in every case; system
  and pr2 identical): FP16 TN 16×2×1048576: **34.4×** (1.999 ms vs
  0.058 ms). FP32 TN K=16384 family: 1×1 **8.8×**; 2×2–64×64 **≈6.3×**;
  100×100 3.6×; 128×128 3.8×; 256×256 2.7×; 512×512 1.63×; 1×4096 1.29×.
  Base2 costs are the same order (100×100 4.5×, 128×128 5.9×, 256×256
  4.5×, 512×512 1.56×, 1×4096 1.32×).
- **No flip is between equals** — the cheapest flip measured still costs
  1.29×. A caller that passes a small workspace allowance silently eats
  up to 34× on these shapes.

## #38 Batch cliff — **CONFIRMED on system ROCm 7.2.4**

Both batch ladders re-run on the stock stack (job `20261231-115402-w2v-sys3840`,
dir `wave2b-results-20261231-115402`); correctness carried on every bench
row (FP32 max-abs error 0 at every batch count; BF16 0.0039, the dyadic
grid step, constant).

- Tiny FP32 NN 16×1×3 per-GEMM: B=1 4.119 µs → B=4096 0.0097 µs →
  B=65536 0.0088 µs → **B=139776 0.00254 µs** — the tuned-entry drop
  reproduces on stock (PR build: 0.0025 µs). Algo hash changes exactly at
  B=139776 (…b9fa0621 → …82bc2c29).
- Mid BF16 NN 128×128×4096: B=1 11.878 µs (11.3 TF) → **B=16 2.234 µs
  (60.1 TF, the knee)** → B=256 4.624 µs (29.0 TF) → B=4096 3.598 µs
  (37.3 TF). Worse-after-16 confirmed on stock, matching the PR build
  (2.24 µs / 59.9 TF; 4.64 / 28.9; 3.60 / 37.3).

## #35 Error-vs-K — **SPLIT: BF16 flat CONFIRMED; the FP16/FP32 "exactly 0" is DEAD**

Rerun with random inputs (mode `35r`, PR stack; jobs incl.
`20261231-112024-w2v-35r2`). The original harness fill was dyadic *and*
the random fill has its own slip (uniform on [−1, 3), not zero-mean —
rel-L2 conclusions unaffected; recorded here so nobody quotes the fill
wrong).

- **BF16 flat: CONFIRMED under random inputs too.** rel-L2 0.0011–0.0018
  across K 1024→1048576 at both 128×128 and 256×256 — no cliff, no
  step-jump. (128×128: 0.001767, 0.001712, 0.001584, 0.001457, 0.001214,
  0.001137. 256×256: 0.001759, 0.001688, 0.001615, 0.001476, 0.001262,
  0.001724.)
- **FP16/FP32 "exactly 0": RETRACTED — input artifact, as suspected.**
  Real curves: FP16 ≈ 2.1–2.2×10⁻⁴, flat in K where measurable
  (K ≤ 16384). FP32 ≈ 1×10⁻⁷ at 128×128, growing gently at 256×256
  (7.6×10⁻⁸ → 1.68×10⁻⁶ over K 1024→1048576, ~random-walk growth).
  No cliff in either.
- **New observation (not claimed as a library bug):** FP16 NT at
  K ≥ 65536 with random inputs did not finish a single GEMM+reference
  row within 240 s — 6 of 6 rows (128×128 and 256×256 × K 65536,
  262144, 1048576), reproducible across two independent runs, while the
  same shapes complete instantly with dyadic inputs and BF16/FP32
  complete with the same random inputs. Probed properly in #44.

## #36 Determinism — **CONFIRMED on system ROCm 7.2.4**

21 shapes × 200 runs on the stock stack (dir
`wave2v-results-system-20261231-110826`): 1 distinct bit pattern per
shape, 0 diffs. Combined with the original 1,000-run PR-stack pass, the
claim scope now covers the release stack.

## #40 Interference — **CONFIRMED on system ROCm 7.2.4**

Same three pairs on stock (dir `wave2d-results-20261231-115512`):
long-K + long-K slowdowns 1.933×/1.963×, aggregate **0.513×** (PR: 0.534×);
prefill + mid 0.865×/0.947×, aggregate **1.056×** (PR: 1.063×);
mid + mid 1.040×/1.039×, aggregate **0.962×** (PR: 0.967×). All within
noise of the PR-build numbers.

---

## What survives for a GitHub post

- **#34** — yes, as measured on stock 7.2.4 (11 shapes, ratios, both
  solutions verified correct).
- **#37** — yes, with costs (up to 34.4×); note the merge-base exception
  honestly if the base is mentioned.
- **#38** — yes (stock-stack ladders, tuned-entry drop at B=139776,
  mid-shape knee at B=16 then worse).
- **#35** — only the corrected version: BF16 flat; FP16 ~2.2×10⁻⁴;
  FP32 ~1×10⁻⁷ with gentle growth. The original zeros must never be
  quoted.
- **#36 / #40** — clean results; supporting material, not headline
  findings.

Recorded incidents from this verification (kept, not hidden): the first
`35r` job was killed by the agent's 600 s silence watchdog because the
wrapper PIPE-captured subprocess output instead of streaming it — rerun
streamed and completed; hand-typed SHAs were replaced by machine-written
pins after an early scripting failure.
