# FP8-2000 MOE family — session-8 standard remainder (28 of 41 cells)

Vehicle: jobs/moe_std1.py (VM fixtures on the session-8 MoE fixture family).
Several pre-written job notes were wrong against their own measurements
(#1395, #1411, #1435, #1437) and are corrected here; #1395 was rebuilt with
true local grid steps after its first construction reported a nonsense 0%.

## Headlines

- **The router is the sensitive part, and the cheapest to protect** (#1381,
  #1417): router-only FP8 damage 0.1646 vs experts-only 0.0264 — 6× — and
  both together (0.1667) ≈ the router alone. Keeping only the router exact
  recovers the experts-only level (0.0264) for ~0.01% of the expert bytes.
  Protect the router first; it is not close.
- **At equal bytes, all-FP8 beats half-the-experts-in-BF16 by 67×** (#1439):
  0.0264 vs 1.770. Removing half the experts and rerouting destroys the
  mixture in this fixture (random experts are not interchangeable — the
  rerouting damage is fixture-inflated, but the direction is decisive and
  matches #1407: pruning damage 1.459 swamps FP8's 0.026, and the combination
  is NOT super-additive, it is just the pruning).
- **Protection budget: heat beats sensitivity when sensitivity is uniform**
  (#1396): protecting the 8 hottest experts gives 0.0187 vs 0.0243 for the 8
  most sensitive (solo damages are all ≈0.0265, so sensitivity carries no
  signal here; usage does). The shared expert is the extreme case (#1387/
  #1388): equal bytes to any routed expert, but its damage lands on 100% of
  tokens — protecting it is worth ~7× protecting the hottest routed expert.
- **Temperature does not buy flip resistance** (#1437, corrected): flip rate
  is 0.2197 at router temperatures 1.0, 1.5 and 2.5 alike — with amax-refit
  scales the quantiser is scale-equivariant, so flattening the router
  flattens the grid with it. Noise-robustness training would have to change
  the logit SHAPE, not just its scale, to help.
- **Expert damage neither averages out nor accumulates in k** (#1401):
  0.0264 at k=1 through k=16. And in-model, every expert's solo damage is
  diluted 2.5–6× by the mixture (#1434: in-model 0.004–0.011 vs weight-level
  0.0265) — no expert is invisible, all are damped. Damage grows sub-linearly
  with converted MoE layers (#1436: 0.0040 → 0.0110 over 1→6 layers), no
  plateau and no routing adaptation in a fixed router.

## Per-cell verdicts

- #1384 usage weighting: hot experts carry a plurality, not a dominance —
  top-5 experts hold 36.7% of usage-weighted damage; weighted and unweighted
  means are identical (0.0264) because solo damage is uniform.
- #1386 cold-expert exposure: per-token damage on cold-routed tokens equals
  hot (0.0265 vs 0.0264). A domain shift does not reveal WORSE error; it
  reveals the SAME error on tokens calibration never exercised.
- #1395 small updates under FP8 storage (repaired): an update of 0.1 local
  grid steps is rounded away 52% of the time; 0.5 steps 16%; 1 step 8.4%;
  2 steps 4.3%. Fine-tuning under FP8 storage silently drops about half of
  sub-0.1-step updates.
- #1397 flip harm: 284 flips measured; flipped-to experts have ~zero weight
  correlation with the original (0.0006) and harm does not fall with
  similarity (corr −0.06). In this fixture experts share no structure for
  flips to be softened by — stated as a fixture limit; real experts may
  differ.
- #1411 early vs late router flips (corrected): 0.4074 vs 0.4062 — no
  difference. The local logit-quantisation damage swamps any propagation
  effect in this fixture.
- #1423 fine-grained experts: no meaningful penalty (0.026545 vs 0.026445
  coarse) — 250 samples per expert scale is already past the estimation
  cliff (cf. CALIB #1090, where the cliff sits at ~200–400 rows for
  activation scales).
- #1427 adapter merge per expert: totals equal (0.026421 merged vs 0.026425
  separate) — the adapter-fidelity distinction lives in the delta-recovery
  measure (CONV #1269/#1270), not in totals.
- #1430 SR on expert outputs: RNE bias −3.7e-5 vs SR +2.0e-5 on a hot
  expert's output block — both negligible at this scale; SR halves a bias
  that was already ~0.
- #1431 outlier-channel budget: spreading protection across 16 experts
  (0.0118) beats concentrating it on the hottest 4 (0.0138) at equal
  protected-channel count.
- #1435 protection order (corrected assembly): with #1396's numbers, heat
  order beats sensitivity order when sensitivity is uniform; depth order
  has no signal at all in this fixture. The general rule the data supports:
  protect by usage × sensitivity, in that order of importance.
- #1412/#1413/#1420/#1422 (rate models in the job output): FP8 halves
  reload/transfer/streaming times at any bus rate; the thresholds that move
  are the memory ones (working set, page cache), not the latency ones —
  small-expert reloads are launch-bound either way, and per-token expert
  streaming is not viable at either format against an ~8 ms decode step.
- #1414 straggler: assembled from the exact layer-24 loads — FP8 routing
  leaves max load (110 vs 111) and overflow counts (54 vs 54) unchanged.
- #1419/#1433 (record): no grouped FP8 kernel exists in the torch lane
  (LANE #1735), so grouped-form crossovers and divergences are undefined on
  this stack; the loop path's costs are launch-bound (LANE #1739/#1779).

Left QUEUED: the six row-blocked router cells (annotated in the fast batch)
plus #1410, #1415, #1424, #1425, #1426, #1438, #1440 (model-session cells,
annotated).
