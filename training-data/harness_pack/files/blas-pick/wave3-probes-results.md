# AnyChip wave 3 — probes #41–#45 (Dec 31, 2026)

Run after the wave-2 verification, same discipline: sequential jobs,
heartbeats, full output kept. Harness `wave2_bench_v2.cpp` (adds TT
layout, input-class fills, batch-pick mode `bp`) + `run_wave3.py` +
`run_pickwatch.py`; VM masters in `~/workspace/nt-validation/packet/`.
Raw data on the PC in `~/rocm-pr16616-nt-validation-20261230/` under
`pickwatch-results-*`, `wave3-results-*`, `wave3-census-*` — each with
`environment.txt`. GPU: RX 9070 XT (gfx1201) unless a section says
gfx1010. `TENSILE_AUTO_GSU_ALGO=1` on all 9070 runs. Nothing posted
anywhere.

---

## #41 Pickwatch — panel frozen; stock 7.2.4 and the PR build pick identically

Panel: the union of the #34 sweep grid and the #37 subset — **176 unique
shapes**, frozen in `pickwatch-panel.json` (copy in this folder; PC
original in the packet dir). Picks (solution index + algo hash) recorded
at workspace {0, 4, 32, 256} MiB on system / base2 / pr2
(jobs `w3-pickwatch`, dirs `pickwatch-results-<stack>-20261231-1157*`).

- **System 7.2.4 vs PR build: identical pick on 176/176 shapes — same
  index and same algo hash at 32 MiB.** On this panel the PR build's
  picker behavior is indistinguishable from stock.
- **Merge-base differs on 176/176 by index and hash** — indices shifted
  by family (−50 BF16 NT, −57 BF16 NN long-K, −151 FP32 TN) and hashes
  differ panel-wide, i.e. a different library build. Its pick *behavior*
  matched (verification: same slow shapes, same flip pattern 12/13, same
  ratios), so conclusions carry across builds; **raw indices do not —
  they are build-local. The panel + hash recording is the portable
  artifact.**
- Workspace flips inside the panel: **33 shapes per stack**, same count
  on all three stacks (the #37 thirteen are a subset).
- Identity note: the heuristic API exposes index + algo hash, not kernel
  names; "kernel family" is recorded as the hash. Family names
  (MT tile sizes) are not exposed by this API.

## #42 Decode panel — the 17× species does not bite at batch 1; one 1.6× shape does

Shapes from the real model: **Muse Glimmer 1.5** (27.85B params, 52
layers, hidden 6656, head_dim 128, Q 4096 = 32 heads, KV 256 = 2 KV
heads, intermediate 19968, vocab 202048), read from the model's own
`master-inventory.json` on the PC
(`/mnt/nvme-stage/our-exl3/doors/glimmer/`). Per-layer decode GEMMs at
batch 1 (M=1), graded pick-vs-best-of-8 with both solutions checked
against the FP64 reference, BF16 + FP16, NT + TN, on pr2 and system
(dirs `wave3-results-pr2-20261231-115946`, `wave3-results-system-20261231-120045`).

Worst shape on both stacks, both dtypes: **q / attn_gate projection**
(M=1, N=4096, K=6656):

| dtype | layout | pr2 ratio | system ratio |
|---|---|---|---|
| BF16 | NT | 1.613 | 1.605 |
| FP16 | NT | 1.607 | 1.602 |
| BF16 | TN | 1.213 | 1.218 |
| FP16 | TN | 1.166 | 1.165 |

Everything else is ≤1.11×: k/v ≤1.113, o ≤1.046, gate/up ≤1.104,
down ≤1.085, lm_head ≤1.075 (NT lm_head is exactly 1.0 — pick = best).
Every pick and every best was numerically correct (BF16 pick/best
rel-L2 identical per shape, 0.0015–0.0019; FP16 0 under dyadic inputs).

**Verdict:** at real decode shapes the picker leaves at most ~1.6× on
one projection and ≤~1.1× elsewhere — the tiny-output long-K 17× misses
of #34 are a synthetic-shape species, not a decode tax. (Decode is
memory-bound at M=1; these ratios are picker deltas within that regime.)

## #43 BLAS existence census — gfx1201 fully covered; gfx1010 nearly empty

### gfx1201 (system 7.2.4, hipBLASLt heuristic, 3 shapes per cell)

Every FP32/FP16/BF16 × NN/NT/TN/TT cell returns a full 8-candidate set
with tuned performance — pick TF scales with shape (e.g. FP32
17.0/6.6/26.9 TF across 512×512×4096, 128×128×16384, 2048×2048×4096;
FP16 up to 134 TF; BF16 up to 133 TF). No empty cells, no single-generic
cells. (Full table: `wave3-results-system-*` phase-43a rows; several
cells also show pick < best-of-8 — that is #34's territory, not absence.)

FP8 (via the framework route, torch 2.11.0+rocm7.2 `_scaled_mm`,
device = 9070 XT; dir `wave3-census-fp8-20261231-123154`): **exists and
is tuned** — e4m3 209.9 TF and e5m2 202.7 TF at 2048×2048×4096 vs the
same-shape BF16 matmul reference at 118.9 TF; 91 TF at 512×512×4096;
13.9 TF at 128×128×16384. Finite outputs everywhere.

### gfx1010 (RX 5700 XT) — **BOARD-ONLY per Cory's rule: personal Findings Board yes, GitHub NEVER**

Routes per Job C (dirs `wave3-census-gfx1010-20261231-123203` — first
attempt, wrong libpath convention, all rc=103, kept for the record — and
`wave3-census-gfx1010b-20261231-123406`, Job C's exact route: bench5700
name-selected device, seed libpath to the gfx1010 dir itself):

- **System hipBLASLt: no path in any cell.** Heuristic returns zero
  solutions (rc 103 / "file not found" for the gfx1010 library dir,
  which does not exist in `/opt/rocm/lib/hipblaslt/library/` — only
  gfx1201 ships). Matches #39.
- **Seed install (`~/hipblaslt-gfx1010-install`): exactly one working
  cell found — FP32 NT.** 128×128×4096 runs at 0.73 TF, max_abs_err 0,
  algo hash 18584c493377d1ca (the single generic kernel; matches Job C's
  flat ~0.74 TF across its 19-shape NT ladder). FP32 NN and TN at the
  same shape: no heuristic. FP32 NN at 512×512×4096 and
  1024×1024×16384: no heuristic. FP16 and BF16, all layouts tested:
  no heuristic. TT (via bench_v2, corrected libpath): no path
  (rc 100 seed / rc 103 system).
- **Torch/rocBLAS route: unusable in this configuration** — torch
  2.11.0+rocm7.2 segfaults (exit −11) on any matmul attempted on the
  5700 (FP32/FP16/BF16 and FP8 alike). Recorded as a torch-route
  failure, not as rocBLAS evidence; Job C's direct rocBLAS result
  (system rocBLAS aborts on gfx1010 GEMMs) stands separately.
- Census caveat: the seed pass ran without the power/control fix set
  (existence only); the one live cell's 0.73 TF matches Job C's
  with-fix measurement anyway.

**Census summary:** gfx1201 — 13/13 dtype cells (incl. FP8) have tuned
paths in all 4 layouts (FP8 layout coverage is framework-mediated).
gfx1010 — 1 of 13 cells (FP32, NT layout only) has any hipBLASLt path
at all, via a side-installed seed library, and it is a single generic
kernel.

## #44 Error vs input distribution — FP16 long-K is input-fragile in two distinct ways

NT 128×128, PR stack (dir `wave3-results-pr2-20261231-120548`), four
input classes vs the FP64 reference: **rand** (the #35 rerun fill,
uniform [−1,3)), **wide** (sign × 10^U(−6,2)), **denorm** (|x| < 2⁻¹³,
~half the mass FP16-denormal), **floor** (zero-mean, |x| ∈ [0.01, 1],
no denormals). System-stack spot rows in the same job series
(`wave3-results-system-20261231-120045`, phase 44s).

BF16 (all classes, all K): 0.0011–0.0017 — input class is a non-event.
FP32: rand 1.2e-07 → 2.4e-07 (K 65536 → 1048576); wide/denorm/floor
4e-07–2.3e-06 — class moves FP32 error by ~an order of magnitude at
K=1M, all still negligible.

**FP16 is the story** (rel-L2; "—" = did not finish within 240 s):

| class | K=4096 | K=65536 | K=1048576 |
|---|---|---|---|
| rand | ~2.2e-04 | — | — |
| wide | (completes) | — | — |
| denorm | (completes) | **1.0** | **1.0** |
| floor | 2.08e-04 | 2.14e-04 | 1.09e-03 |

- rand and wide **hang past 240 s** at K ≥ 65536 (rand also confirmed
  on the system stack; dyadic inputs complete instantly — §#35).
- denorm-heavy inputs complete instantly but return **rel-L2 = 1.0**:
  the outputs carry no signal vs the reference (consistent with
  denormal-range values being flushed to zero somewhere in the path;
  this probe does not separate input-flush from output-flush).
- floored inputs — same distribution family minus small values —
  complete with normal FP16 error. So the hang is **not** caused by
  denormal inputs; it tracks the ordinary/wide-range classes.
- Mechanism for the hang is **not established** and is not claimed.
  What is established: reproducible, data-dependent, FP16-only,
  K ≥ 65536, on both the PR build and stock 7.2.4.

## #45 Batch-pick sensitivity — the pick is a function of batch count on 4/4 shapes

Pick index recorded at fixed 32 MiB workspace for B ∈ {1, 16, 256,
4096, 16384, 65536, 139776} (mode `bp`, layout-only — no buffers).
System and pr2 tables are **identical on every row**.

| shape | B=1 | B=16 | B=256 | B=4096 | B=16384 | B=65536 | B=139776 |
|---|---|---|---|---|---|---|---|
| FP32 NN 16×1×3 | 13884 | 13912 | 13894 | 13894 | 13894 | 13894 | **13861** |
| BF16 NN 128×128×4096 | 4379 | 4399 | 4407 | 4407 | 4407 | 4407 | 4407 |
| BF16 NT 128×128×262144 | 4328 | 4330 | 4348 | 4348 | 4348 | 4348 | 4348 |
| FP16 TN 16×2×1048576 | 9983 | 10640 | 10576 | 10639 | 10639 | 10639 | 10639 |

- Every shape flips at least once along the batch axis; the FP16 TN
  shape flips at nearly every step (9983 → 10640 → 10576 → 10639).
- The tiny shape's final flip lands exactly at B=139776 on index 13861
  — the tuned entry behind #38's per-GEMM drop, now tied directly to a
  pick change.
- Combined with #37 (workspace) and #41 (build): **a "shape's pick" is
  not a property of the shape — it is a function of shape × batch ×
  workspace × library build.**

---

## Incidents kept on the record

- First wave-3 run (`wave3-results-pr2-20261231-115920`) failed every
  row: the runner wrote str to a binary stdin pipe (TypeError). Fixed
  (encode writes), rerun clean; the failed dir is kept.
- First gfx1010 census attempt used the parent library dir as the
  Tensile libpath and reported rc=103 everywhere including the seed;
  the corrected Job C route (libpath = the gfx1010 dir itself) found
  the FP32 NT cell. Both attempts are in the record above.
