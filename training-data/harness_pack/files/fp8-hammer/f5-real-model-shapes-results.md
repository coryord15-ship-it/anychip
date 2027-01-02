# F5 — Real-model shapes: results (Dec 31, 2026)

200/200 cells executed (200 pick records; PC `~/fp8-hammer/results/
f5.jsonl`). Glimmer 1.5's 8 layer GEMM types + Qwen4's 6 (verified
hybrid config), M ∈ {1, 512, 4096, 16384} (Glimmer) / {1, 512, 4096}
(Qwen4), NT + TN, both FP8 formats, pick-vs-best-of-8 protocol.

**Counting note:** the driver reported "168/200" at completion — a
distinct-signature artifact in its bookkeeping: Glimmer's k and v
projections are the same shape (256×6656), as are gate and up
(19968×6656), so 32 cells share signatures with 32 others. All 200
cells genuinely ran; the results file holds all 200 records, and the
shape-identical pairs agree within noise, as they should.

## Verdict: real shapes are benign

- **Worst pick at any real-model shape: 1.663×** (Qwen4 o-projection
  decode, 1×2048×4096, both formats ~1.66). Mean ratio: decode 1.077,
  prefill 1.093. **Zero cells above 2×** — against F1's synthetic-grid
  worst of 6.01×, the picker behaves at the shapes models actually run.
- The two biggest prefill cells also carry the family's largest
  absolute waste: Glimmer down/gate-up at M=16384 run 26.7 ms picked
  vs 19.0–19.5 ms best (1.34–1.41×) — ~7 ms per layer-GEMM call left
  on the table at long-context prefill.
- Peak FP8 rate seen: **330 TF** (e4m3 TN, 512×4096×6656) — above the
  wave-3 census's 210 TF at 2048³; the FP8 path likes these bigger,
  TN-shaped problems.
- Correctness: 188/200 cells exactly 0 (dyadic regime). The 12 nonzero
  cells are all lm_head shapes (N=202048 / 248320) at M ≥ 4096, rel-L2
  0.0013–0.0017, pick error identical to best error and identical
  across e4m3/e5m2 — the signature of the harness's BF16 output
  fallback at huge outputs (D = M×N exceeds the FP32-out threshold),
  i.e. output rounding, not a kernel defect. Disclosed, explained,
  benign.
