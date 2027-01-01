# Campaign records

Measured work committed after the Dec 26, 2026 registry drop, synced
Jan 1, 2027 on the project owner's order. All runs: RX 9070 XT
(gfx1201), Linux, stock ROCm 7.2.4 unless a record says otherwise.
Verdicts keep their scope and comparison basis attached — a scoped
verdict flattened into an unscoped claim is a defect, not a summary.

## fp8-hammer/ — the FP8 Hammer (Dec 31, 2026)

1,990 executed tests (2,026 designed; the 36-cell shortfall is F3's
refinement brackets closing early — no filler cells were run).
Full verdicts: `FP8-HAMMER-VERDICTS.md`; per-family results in
`f1..f9-*-results.md`; run log and cell manifest alongside.

Headlines, with their bases:

- **Worst FP8 pick 6.01×** — e5m2 TT at 1×6656×4096 (a Glimmer
  decode-row shape). FP8's pick disease is a TT-orientation /
  decode-row species. At real model shapes picks are benign
  (worst 1.66×, mean ~1.09) and the format peaks at 330 TF.
- **NN gap: there is no gap.** All 320 census cells return candidates
  and every first pick runs, in every orientation. NN FP8 kernels
  exist and are slower — the Dec 12 "no fast FP8 NN kernel" profile
  claim is superseded (see the correction in
  `profiles/gfx1201.json`).
- **Long-K crossover: none — a mid-K valley instead.** On the
  hipBLASLt NT lane FP8's lead over BF16 grows with K (6.0× at
  128×128, K=524288; no flip to K=1M). The FP8-below-BF16 region is
  short/mid K at small geometries: deepest 0.80× at 256×256, K=2048.
- **Scale granularity buys ~nothing** (per-tensor = per-row =
  block-32 = block-128 on GEMM error, identical to 3 decimals);
  emulated block scaling costs 4–17× speed. Format choice matters
  (~2× error e4m3 vs e5m2); scale-mode choice, on this evidence,
  does not.
- FP16's input-fragility diseases (long-K hangs, denormal garbage)
  **do not exist in FP8** (F7). Workspace flips 0/64 and the
  B=139,776 batch cliff is absent in FP8 (F8). Native FP8
  accumulation is exact; FP16-rounded partials are the only lossy
  accumulation path (F9).

## fp8-2000/ — the 2,000-idea FP8 campaign (Dec 31, 2026 – Jan 1, 2027)

2,000 distinct FP8 questions (distinct questions, not shape
variations), run in 9 coordinator sessions to end state.
**Final ledger: 1,789 DONE · 4 ANSWERED · 183 BLOCKED (missing piece
named) · 24 NOT-RUNNABLE (reason named) · 0 QUEUED = 2,000.**
The full ledger is `LEDGER.md`; the session-by-session record is
`CAMPAIGN-LOG.md`.

Selected findings (full list in the campaign log, session 9 entry):

- The per-tensor FP8 sensitivity map is **flat** on both 30B-class
  checkpoints (e4m3 clamped rel-RMS 0.0265, IQR ±0.3%, all layers and
  kinds) — per-tensor protection schemes have nothing to select.
- Emulated FP8 beats the native torch FP8 route at decode rows
  (M ≤ 8): the native route pays the transpose/repack cost (W23).
- FP8 KV is at parity with BF16 KV on loss and planted-needle recall
  to ctx 4096; INT8 KV is marginally worst of the three; llama.cpp
  q8_0-KV generations are character-identical to f16-KV at 384 tokens.
- The FP8 convert is exactly one hardware instruction at −O2/−O3 and
  a 25–30× software path at −O0; gfx1100/gfx1030 compile it to ~100
  software instructions; gfx942's ROCm 7.2.4 header cannot construct
  the OCP FP8 types at all.
- Split-ladder reversal (session 2): the FP8 split ranking **flips
  under block scaling** — block-32 e2m5 is the best cell on both
  checkpoints (Glimmer 0.0068, Qwen4 0.0058), beating block-32 e4m3
  by 3.4×/4.5×. "e4m3 is best" is an unscaled-only truth.

## fp8-2000/WHY-PHASE-LOG.md — the WHY phase (Jan 1, 2027 →)

Phase 2: mechanism hunts for the campaign's unexplained anomalies
(W1–W36), under the owner's framing — every verdict states
(1) what's better, (2) the scope where it holds, (3) the mechanism
only as deep as (1) and (2) need.

Session 1 closures (Jan 1, 2027):

- **W36 CLOSED** — our numpy bulk emulation lane silently erases NaN
  at two comparison-guard stages; a planted-NaN GEMM comes out
  all-finite plausible garbage. Native lane is the better path for
  NaN-sensitive checks; an in-lane fix is demonstrated in the log.
- **W23 CLOSED** — there is no torch transpose kernel on this path:
  `.t().contiguous()` is a TensorIterator elementwise copy, and every
  dtype hits the wall (bf16 32.8 GB/s at 4096² vs ~930 GB/s copy).
  Better: fuse the transpose; never a standalone torch transpose.
- **W20 CLOSED** — at LD+1 the candidate set and pick are identical;
  the pick's kernel sits in an alignment-sensitive subset (+24%).
  Better: pad B's leading dimension to a multiple of 16 (free).
- **W3 CLOSED** — the picker treats MAX_WORKSPACE_BYTES as an
  eligibility filter: over-allowance candidates are absent from the
  returned list, and every flip rung is exactly the winner's declared
  workspace (64 KiB–4 MiB). A ws=0 caller silently eats up to ~9.8×
  (FP32 family) / ~34–70× (FP16 skinny shape). FP8's pick declares
  0 workspace, so the filter never binds on it.
- **W1 CLOSED as better path + scope; hang mechanism OPEN (named).**
  The denormal rel-L2 = 1.0 is one solution's FTZ FP16 store (wave-3
  pick 10812); other solutions return denormals at 1.97e-04. The
  >240 s stalls did **not** reproduce in any configuration on
  Jan 1, 2027 and are bounded to the Dec 31 wave-3 sessions; the
  remaining unknown (that day's device/queue state) is named in the
  log. Kept off GitHub per the standing decision.
- **W2 CLOSED** — candidate generation is healthy (196 returned at
  FP16 NN 4×4×65536); the static ranking prices no split-K
  parallelism for a 16-output problem. Better: time the candidate
  list or force split-K (pick 0.556 ms vs best 0.022 ms, 25.0× on
  Jan 1; the wave-2 record's 17.1× is the same species).
- **W6 CLOSED, with a correction** — the mid-K valley reproduces at
  exactly one deep geometry today (256×256×2048 NT, pick ratio
  0.80×, best-of-top-8 0.85×): mostly a pick artefact with a small
  genuine residue. The Hammer's 512² band does not reproduce
  (1.02–1.11×); TN/NN show no valley. At the deep geometry itself,
  BF16 is simply the better pick today.
- **W11 CLOSED** — "FP8's lead grows with K" is a **best-vs-best**
  fact (to 5.70×) and is **false pick-vs-pick**: FP8's non-split pick
  degrades to 5.20× off its own best, and BF16's split-K pick wins
  at K=65536/524288. Any long-K FP8-vs-BF16 claim must name its
  comparison basis.
- **W34 CLOSED** — the e4m3/e5m2 error anti-correlation (ρ = −0.239)
  is grid nesting: e5m2's normal-range grid is a sublattice of
  e4m3's. Dual-format averaging genuinely cancels storage error;
  independence assumptions overstate joint error.
- **Added item — INT4 WMMA CONFIRMED.** `v_wmma_i32_16x16x32_iu4`
  is in the gfx1201 disassembly, correctness exact, **IU4 185.2 TOPS
  vs IU8 93.1 TOPS** (register-resident issue-rate bound, matrix
  TOPS — kept separate from shader-core packed-dot numbers).
  Library exposure: none (no hipBLASLt path; rocWMMA 7.2.4 headers
  carry no iu4 instantiation). Recorded as substrate in
  `profiles/gfx1201.json`.
  **Correction (Jan 1, 2027):** this entry originally read IU4 370.4
  TOPS vs IU8 186.1 TOPS. Those figures are superseded: the WHY-era
  rig counted 2× the MACs of the dense tile span, and the settlement
  recount on the single tops_v1 basis gives 185.2 / 93.1. The
  corrected records are the substrate entries in
  `profiles/gfx1201.json` (commits adc0954, c9d8ea8).
- **Added item — SWMMAC:** the first probed builtin spellings are
  not accepted by ROCm 7.2.4's clang (toolchain-not-exposed, not a
  silicon verdict); with the exact signatures supplied via Grok,
  session 2 confirmed all 11 variants. Both halves are in the log.

## picker-waves/ — picker probing waves 2–4 (Dec 31, 2026)

- Wave 2 (`WAVE2-LOG.md`, `wave2-verification.md`): worst-pick hunt
  (headline 17.28×/17.15×/8.69×, tiny-output long-K shapes, PR
  build; best = best of 8 heuristic candidates), workspace flips,
  determinism, error-vs-K.
- Wave 3 (`wave3-probes-results.md`): the 176-shape pickwatch panel
  is frozen (`pickwatch-panel.json` in the source record); stock
  7.2.4 and the PR build pick identically on 176/176 shapes — raw
  solution indices are build-local, the panel + algo-hash recording
  is the portable artifact. At batch-1 decode shapes from the real
  Glimmer model, the 17× species does not bite (worst 1.61×).
- Wave 4 (`WAVE4-LOG.md`): the parked-queue run — per-item verdicts
  for probes #2–#5, #8–#21, #24–#32, #46–#50, including the 5700 XT
  emulated-paths reruns (standing rule: 5700 XT legs run through the
  project's emulated paths only; 5700 material is personal-record
  only, never posted to GitHub).
