# FP8-2000 SPARSE family — session-8 standard remainder (9 cells)

Vehicle: jobs/sparse_std1.py (VM numpy fixtures). Two pre-written job notes were
wrong against their own measurements (#967, #972) and are corrected here.

- #967 experts-per-token vs dense-layer statistics: essentially NO effect in
  this fixture. Activation kurtosis moves 3.14 (k=2) → 3.07 (k=8) and cast
  error is flat at 0.0265 — averaging even 2 experts over 128 dims is already
  deep in central-limit territory, so the dense layers see the same statistics.
- #972 fixed-pattern sparsified gradients + FP8: no added bias. Final drift
  fixed-pattern FP8 0.02817 vs fixed-pattern BF16 0.02818 — identical. Per-step
  top-k drifts furthest (0.04230) because the pattern itself keeps moving. The
  compounding-bias story the cell hypothesises does not appear.
- #998 pruning one expert spreads: with routing frozen, damage is 0.0938; with
  a one-step routing feedback, 0.1126, with only 9 of 1024 tokens changing
  expert. The spread is real but modest — routing shift adds ~20% on top of
  the local damage.
- #1001 dropping a whole layer: end-to-end distortion 0.1691 in the chained
  fixture (the dropped layer's absence, not FP8, is the distortion; FP8's own
  per-layer error is ~0.026). Construction note: the run's two comparison arms
  coincide, so the verdict rests on the single end-to-end number.
- #1003 FP8 momentum + sparse gradients: no FP8-specific bias. Update-mass
  ratio (frequent vs rare coordinates) is 1.874 with FP8 momentum vs 1.932
  with BF16 — the frequent-coordinate tilt comes from the update structure,
  not the momentum format.
- #1014 mid-sequence pruning with frozen scales: slow degradation — frozen
  scale error 0.0266 → 0.0275 → 0.0291 at steps 4/8/15 under +2%/step drift,
  vs fresh-scale 0.0264 throughout. (Real-capture staleness: CALIB #1066.)
- #1016 2:4 sparsity train-time vs inference-only: identical (0.3666 vs
  0.3667). The mask is the damage; when it is applied does not matter.
- #1023 sparse storage of identical FP8 codes: bitwise identical outputs
  (max diff 0.0) — compressed storage is a re-indexing, not a numerics change.
- #1029 gradient sparsity → next-step activation scales: the next layer's
  amax scale moves 1.1% — a real coupling, small at these magnitudes.
