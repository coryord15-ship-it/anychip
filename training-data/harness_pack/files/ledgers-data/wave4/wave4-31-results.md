# AnyChip wave 4 — #31 Learned picker (Dec 31, 2026)

**Verdict: THIN — scoped down hard by what is actually on this VM. The one
fully-validated piece is a lookup rule, not a learned predictor; the learned
classifier beats its (weak) baseline in-sample and modestly out-of-band, on
too few rows to ship.** Headline: bad-pick stump leave-one-shape-band-out
**9/14 = 0.643** vs 0.500 baseline on the assembled rows; pick-*identity*
prediction across shapes is **0/7 by construction** (indices are build- and
family-local). Code: `wave4/learned_picker.py`.

## The data problem, stated first

The queue entry assumed the pick maps are on this VM. They mostly are not:

- `pickwatch-panel.json` holds the 176 panel **shapes only**. The picks
  recorded against them (index + algo hash per stack × workspace) live in
  PC-side dirs (`pickwatch-results-*`) that are not on this VM.
- Wave-2 Job A's 303 rows live in a PC-side `results.jsonl`. The VM record
  (`wave2-joba-results.md`, `wave2-verification.md`) names all 11 offenders
  but only **5 with full shape+dtype+layout+ratio+indices**; the other 171
  swept shapes exist only as the aggregate "noise floor ≈1.00–1.19×".
- What *is* fully recorded on the VM: the #42 decode panel ratios (6 real
  Glimmer shapes, some as ≤ bounds), the #45 batch-pick table (4 shapes ×
  7 batch counts, exact indices), the #37 workspace-flip family (13 named
  shapes), and the #41 panel aggregate (33/176 flip with workspace).

Three scoped predictors were fitted, each only on what its data supports.

## P1 — Bad-pick classifier (pick leaves ≥1.5× vs best-of-8)

14 assembled rows (5 from #34 + 9 from #42; #42 "≤" bounds used at face
value and flagged in the code). Best decision stump:
`log2(M·N) ≤ 4 → bad pick`, in-sample **11/14 = 0.786**.
Leave-one-shape-band-out (bands by output size: tiny ≤64, mid 65–16384,
large >16384; stump re-searched per fold): **9/14 = 0.643** vs the
always-good baseline of 0.500 *on this assembled sample*.

Caveats that keep this from shipping:

- The sample is assembled from named rows, not drawn from the sweep: its
  7/14 bad rate is an artifact. The true base rate in #34's sweep is
  11/182 shapes at ≥2× — against *that* population, "always good" scores
  ~0.94 and no 14-row stump can be shown to beat it.
- The stump's rule (tiny output ⇒ bad) misses the one decode-relevant
  bad pick in the set — Glimmer's q/attn_gate projection (1×4096×6656,
  1.61×, both dtypes) — which sits in the mid band with five good rows.

## P2 — Batch-pick lookup (#45)

The human-readable table (32 MiB workspace; B = 1, 16, 256, 4096, 16384,
65536, 139776):

| Shape | Picks along B | Flips |
|---|---|---|
| FP32 NN 16×1×3 | 13884, 13912, 13894, 13894, 13894, 13894, **13861** | 3 |
| BF16 NN 128×128×4096 | 4379, 4399, 4407, 4407, 4407, 4407, 4407 | 2 |
| BF16 NT 128×128×262144 | 4328, 4330, 4348, 4348, 4348, 4348, 4348 | 2 |
| FP16 TN 16×2×1048576 | 9983, 10640, 10576, 10639, 10639, 10639, 10639 | 3 |

The lookup reproduces its own 28 cells by construction. Leave-one-shape-out
is **0/7 per held shape, in principle**: solution indices are per-family
numbers with no shared space across shapes (and #41 showed they shift by
family across builds: −50 BF16 NT, −57 BF16 NN long-K, −151 FP32 TN), so a
held-out shape's index cannot be predicted from other shapes' indices.
The transferable, validated content is binary: **the pick flips with batch
count on 4/4 shapes**, and the tiny shape's last flip lands exactly at
B=139776 — the tuned entry behind #38's per-GEMM drop.

## P3 — Workspace-flip rule (#37/#41)

`FP32 TN, K=16384 → the pick flips at ≥4 MiB workspace` is **exact on its
named family (12/12 shapes)**, verified on system + PR stacks with costs
1.29–8.8× (plus the FP16 TN 16×2×1048576 point, 34.4×; 12/13 on
merge-base). But the panel contains **33** workspace-flip shapes per stack
and only 13 are named anywhere on this VM, so panel-level recall is at
most **13/33 = 0.39** and precision cannot be computed from VM-side data.
This rule is the closest thing to a shippable fence-table entry the pick
record supports — as a *recorded family*, not a learned generalization.

## Neighbourhood offsets (the #46 free leg, from #34's recorded indices)

Best-of-8 minus heuristic pick: **+5, +5, +5, +3** on four of the five
named offenders — and **+20** on the fifth (FP16 NN 128×128×65536, pick
10834 → best 10854). The ±5-window story in the queue is mostly right but
not universal; a ±5 neighbourhood search would have missed that row's
best candidate entirely.

## What would make this item real

The PC-side raw rows: Job A's `results.jsonl` (303 rows with per-candidate
timings) and the `pickwatch-results-*` dirs (176 shapes × 4 workspaces ×
3 stacks of index+hash). With those on this VM, P1 becomes a fit on
hundreds of labelled shapes with a true base rate, and P3 gets panel-level
precision/recall. Until then, the honest deliverable is the three scoped
artifacts above: a stump that should not ship, a batch lookup that is
exact but shape-local, and one verified flip family for the fence table.
