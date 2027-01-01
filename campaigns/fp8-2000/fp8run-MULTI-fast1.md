# FP8-2000 MULTI family — session-8 fast cells (5, topology simulations)

Vehicle: jobs/emul_vm1.py MULTI section (8 devices, FP8 requantisation per hop
at a global scale; exact reference = FP64 sum).

- #1956 ring vs tree: tree all-reduce errs less (0.0551 vs ring 0.0629) — fewer
  sequential requantisations per element (3 levels vs 7 hops).
- #1957 per-hop growth: 0.0389 (hop 1) → 0.0629 (hop 7), sub-linear. BF16's
  single-hop error is 0.00165, so FP8 exceeds it at hop 1 already — the
  crossover the cell asks for is below one hop.
- #1976 stochastic rounding in all-reduce: bias falls 8× (RNE +0.00148 → SR
  −0.00018) but variance rises 63% (0.0340 → 0.0554). SR trades bias for
  variance, as theory says; whether that is a win depends on which one the
  workload fears.
- #1978 split accumulation: merging FP8 partials in FP8 errs 0.0656; merging
  the same FP8 partials in FP32 errs 0.0259, statistically the one-device
  result (0.0264). The merge precision, not the split, is the cost.
- #1983 FP32 receiver accumulation: FP8-send/FP32-receive errs 0.0275 vs BF16
  all-reduce 0.0017 and FP8-requantised-per-hop 0.0639. FP32 receiving recovers
  most of the FP8 all-reduce penalty (the hop requantisation share), but the
  initial FP8 send quantisation (0.0275) is irreducible — it does not reach
  BF16 accuracy.
