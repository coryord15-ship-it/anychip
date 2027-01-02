# F4 — Scale modes: results (Dec 31, 2026)

192/192 cells, 0 errors. PyTorch 2.11.0+rocm7.2 `_scaled_mm` lane
(the wave-3 census route). Modes: per-tensor (native scalar scales),
per-row (folded-scale emulation), per-block-32 / per-block-128 along K
(block-split emulation — labelled emulations; the native vec-mode
attempt is recorded in the manifest's F4 note). Distributions:
gaussian, outlier-channel (one K-channel ×30), uniform, student-t.
Raw: PC `~/fp8-hammer/results/f4.jsonl`.

## Verdict: granularity buys ~nothing here; emulation costs a fortune

- **Error is flat across scale modes.** GEMM rel-L2 means sit at
  0.054–0.057 for *every* mode × distribution combination; at the
  headline shape (e4m3, 2048×2048×4096) the four modes read 0.03747 /
  0.03746 / 0.03743 / 0.03740 — identical to three decimals. Even the
  outlier-channel distribution does not separate them (worst cell:
  per-tensor 0.0820 vs per-row 0.0794 — noise). On random data, FP8's
  rounding error is set by the format's binade structure, not by how
  finely the scale is fitted; finer scales only pay when a tensor's
  dynamic range *within* a group is the binding constraint, and none
  of these four distributions makes it bind — including the ×30
  single-channel outlier.
- **Speed is where the modes separate.** Native per-tensor and folded
  per-row run at the same rate (the same GEMM; 73.0 vs 73.6 TF at the
  headline shape). The emulated block modes pay for their chunk loops:
  block-128 ≈ 18 TF (4× slower), block-32 ≈ 4.2 TF (**17× slower**).
  Block scaling via emulation is a correctness tool, not a speed path;
  if fine-grained scaling is ever needed on this stack, it has to come
  from native kernel support, not from splitting.
- e5m2 costs its usual ~2× error vs e4m3 in every mode (0.074 vs 0.037
  at 512×512×4096 gaussian) — format choice matters; scale-mode
  choice, on this evidence, does not.

**Lane caveat:** absolute TF in this family comes from the torch
`_scaled_mm` lane and runs below the direct-hipBLASLt lane's rates at
comparable shapes (F1/F5) — the mode-vs-mode comparisons are
same-lane and valid; do not quote F4 TF against F1/F5 TF.
