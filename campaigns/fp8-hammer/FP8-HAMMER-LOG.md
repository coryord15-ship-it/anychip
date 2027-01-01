# FP8 Hammer — campaign log (Dec 31, 2026)

Order: Cory, ~4:15 PM ET — "get super experimental in fp8" / "hammer it —
2000 different fp8 tests." Design: MANIFEST.md (2,026 cells, 9 families,
written before the run). 9070 XT only; 5700 explicitly out (Cory's scoping).

## Pre-run (Dec 31, 2026, ~4:17–4:25 PM ET)

- Wave-4 follow-through confirmed complete (WAVE4-LOG.md final section,
  ~4:15 PM) and the Linux agent idle (`current_job: null`) before any
  hammer job was submitted. No GPU collision.
- Recon job **20261231-161xxx-fp8hammer-recon**: ROCm 7.2.4 / HIP
  7.2.53211; hipBLASLt headers expose the full FP8 scale surface —
  `HIPBLASLT_MATMUL_DESC_A/B_SCALE_POINTER`, `A/B_SCALE_MODE`,
  `A/B_SCALE_POINTER_VEC_EXT`, scale modes VEC32_UE8M0 (+ VEC16/VEC128
  _EXT variants; the VEC128 header comment says gfx1250 — gfx1201 support
  for vec modes is an open question the scale-mode family will answer by
  attempting them). Layout batch attributes present (BATCH_COUNT,
  STRIDED_BATCH_OFFSET) — the F8 batch ladder has its API. hipcc 7.2.4
  present; ~/top5pick and ~/hipblaslt-override on the PC as expected.
- Torch venv confirmed: `~/torch211-venv`, torch 2.11.0+rocm7.2, HIP
  7.2.26015 — the `_scaled_mm` route from the wave-3 census is available
  for families 4/6.
- Qwen4 config verified against the PC's own copy (jobs
  fp8hammer-qwenconfig/2/3): the box's Qwen4-35B-A3B is a hybrid variant
  (hidden 2048; 30 linear-attn + 10 full-attn layers; full-attn 16 heads ×
  256, 2 KV heads; 256 experts × 512, top-8; vocab 248320) — NOT the stock
  Qwen3-30B-A3B dims the manifest draft guessed. MANIFEST.md F5 corrected
  in place with the verified dims; cell count unchanged (72).
- Glimmer 1.5 dims as designed (hidden 6656, Q 4096, KV 256, inter 19968,
  vocab 202048, from its master-inventory.json via wave-3 records).

## Run

### Harness build + smoke (Dec 31, ~4:20–4:31 PM ET)
- `fp8bench.cpp` built clean on the PC (hipcc, gfx1201) from the wave-4
  top5pick protocol. Smoke findings, all fixed or recorded before the run:
  (1) the combined smoke run died mid-file — traced to MY batch-mode bug
  (single-batch A/B buffers reused under full batch strides → illegal
  memory access poisoning the process); batch mode now allocates
  batch-sized operands, retest clean incl. B=139,776. (2) FP8 works in
  every orientation at smoke shapes; NN 1×1×1 returns 4 candidates and
  runs (degen smoke). (3) Dyadic-fill correctness reads exactly 0.0 —
  the known house dyadic-exactness regime (cf. wave-3 #35/#42 caveats);
  deviations would stand out, and splitk's fp16-accumulation cell showed
  a real nonzero 0.00116, proving the checker does bite. (4) Tensile
  prints "autoGSU is calculated" spam on stdout — the driver filters
  non-JSON lines. (5) wsflip smoke: the ws=0 pick at 16×2×1048576
  returned a pick whose timeAlgo run failed (-1) while the ws=32MiB pick
  of the same index timed fine — recorded as-is; the family will show
  whether it's a pattern.

### F1 pick hunting — DONE Dec 31, ~4:28 PM ET (job fp8hammer-f1)
480/480 cells, 194 s, 0 errors, 0 losses. **Worst FP8 pick 6.01×**
(e5m2 TT 1×6656×4096); the 17× species does NOT bite FP8 in this grid —
long-K tiny cells top out ~2.3×. FP8's pick disease is a TT/decode-row
species (TT mean 1.39/1.52; 27 cells > 2×). All picks and bests exactly
correct (rel-L2 0, dyadic regime). Pick is best-of-8 in only 128/480
cells. → f1-pick-hunting-results.md

### F2 NN gap census — DONE Dec 31, ~4:32 PM ET (job fp8hammer-f2)
320/320 cells, 10 s. **No empty cell anywhere**: all orientations ×
formats return candidates (TN 16.0 mean, NN 14.7, TT 13.9, NT 13.3) and
every first pick runs. The "no FP8 NN kernel" absence claim is DEAD by
measurement; the GitHub draft premise must be reframed as a performance
claim built on F1/F5, or not sent. → f2-nn-gap-results.md

### F5 real-model shapes — DONE Dec 31, ~4:44 PM ET (job fp8hammer-f5)
200/200 cells executed (539 s driver wall; one ~200 s stretch at the
16384×19968×6656 cells). The driver's completion line read "168/200" —
a distinct-signature counting artifact in the driver (Glimmer k≡v and
gate≡up shape pairs share cell signatures); the results file holds all
200 pick records, verified by analysis. **Real shapes are benign:
worst pick 1.663×, zero cells > 2×, mean ~1.08–1.10.** Peak FP8 rate
330 TF (e4m3 TN 512×4096×6656). The 12 nonzero-error cells are all
lm_head shapes under the harness's BF16-output fallback (rel-L2
0.0013–0.0017, format-identical — output rounding, explained, benign).
→ f5-real-model-shapes-results.md

### F3 long-K crossover — DONE Dec 31, ~4:49 PM ET (jobs fp8hammer-f3coarse + f3refine)
114/114 cells (78 coarse + 36 refinement, 57 BF16 legs inside cells).
**No long-K crossover exists on the hipBLASLt NT lane** — FP8's lead
grows with K (6.0× at 128×128, K=524288). The real structure is a
mid-K valley: 0.80× at 256×256/K=2048 (deepest), 0.96–0.99 at
512×512/K≈4096–5120, parity band ≤K≈3072 at 128×128. Wave-4 #8's
0.78 pair matches the valley depth — reconciled as the same species,
mis-located by its endpoints. → f3-longk-crossover-results.md

### F9 accumulation — DONE Dec 31, ~4:52 PM ET (job fp8hammer-f9)
112/112 cells, 74 s, 0 errors. Native FP8 accumulation is exact
(dyadic rel-L2 0.0 everywhere); FP32 K-splits are also exact but cost
up to 5.8× time; FP16-rounded partials are the only lossy path
(0.0004 @×2 → 0.0054 @×32 chunks, ~1.6e-4 per boundary, identical for
both formats). → f9-accumulation-results.md

### F8 wave-5 flavors — DONE Dec 31, ~4:54–5:00 PM ET (6 jobs)
380/380 cells. Primes: mean pick ratio 1.52 (degraded vs round grid),
worst 5.75×. LD+1: pick never flips (0/128) but taxes up to +72%.
Batch: **no B=139,776 cliff in FP8** (pick constant B=1→200,000).
Workspace flips 0/64, cold/warm drift 0/32 — both clean negatives.
Degenerate: M=0/N=0 refused cleanly, everything else runs, no hangs.
→ f8-wave5-flavors-results.md

### F7 hostile inputs — DONE Dec 31, ~5:00 PM ET (job fp8hammer-f7)
96/96 cells, 140 s, zero watchdog kills. **The #44 FP16 disease does
not exist in FP8**: no hangs at any fill/K, worst rel-L2 1.64e-4
(wide, K=262144), denormal cells exactly 0. Wrinkle: at
128×128×262144 NT the pick is worse on both axes (4.3× slower, ~5–8×
the best candidate's error — both negligible absolutely).
→ f7-hostile-inputs-results.md

### F4 scale modes — DONE Dec 31, ~5:03 PM ET (job fp8hammer-f4, torch lane)
192/192 cells, 0 errors. **Scale granularity buys ~nothing**: GEMM
rel-L2 identical to 3 decimals across per-tensor/per-row/block-32/
block-128 on all four distributions (outlier channel included).
Emulated block modes cost 4× (block-128) to 17× (block-32) speed.
Lane caveat recorded (torch _scaled_mm TF < direct hipBLASLt lane).
→ f4-scale-modes-results.md

### F6 role splits — DONE Dec 31, ~5:04 PM ET (job fp8hammer-f6, torch lane)
96/96 cells, 0 refusals — mixed e4m3×e5m2 GEMMs run natively.
Error follows the worse operand, symmetrically: pure e4m3 0.0374,
mixed 0.0588–0.0590 (either direction), pure e5m2 0.0743.
→ f6-role-splits-results.md

### CAMPAIGN COMPLETE — Dec 31, ~5:05 PM ET
**1,990 cells executed** of 2,026 designed (F3's refinement needed 36
of its ≤72-cell allowance; every other family ran at full design).
Zero campaign-killing incidents; one harness bug (mine, batch
buffers) caught and fixed in smoke; one counting artifact (driver
signature dedupe display on F5) verified as artifact by record count.
→ FP8-HAMMER-VERDICTS.md
