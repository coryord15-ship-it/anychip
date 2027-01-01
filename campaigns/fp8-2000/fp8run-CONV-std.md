# FP8-2000 CONV family — session-8 standard remainder (19 cells)

Vehicles: jobs/conv_std1.py (VM cost models on measured rates: GPU cast
964 GB/s, LANE #1773; CPU cast, EMUL #1889; FP8 transpose 0.82 GB/s, LANE
#1803) + jobs/conv_1280.py (PC, #1280).

## Headlines

- **Conversion is so cheap that most conversion-strategy questions collapse.**
  Converting 30 GB of weights at the measured cast rate takes ~0.05 s (#1211).
  Eager vs lazy totals are identical over any real session; lazy only adds
  first-use stalls. Speculative conversion waste (#1259) is likewise ~0.05 s —
  the real cost of keeping both copies is memory, not time: BF16+FP8 dual
  storage is 1.5× the BF16 footprint and simply does not fit where FP8 was
  supposed to help (#1212).
- **Fine-tune deltas die in merged conversion** (#1269/#1270/#1271): a delta
  at 1% of base magnitude, converted merged with the base, is recovered with
  rel error 2.46 — the recovered "delta" is quantisation noise. Converted
  separately at its own scale, the same delta survives at 0.026. Total weight
  error is identical either way (0.0265) — the totals hide the delta's fate.
  Convert adapters and deltas separately, always.
- **FP8 round-trip is not a denoiser** (#1279): perturbation error 0.0500 →
  0.0566 after round-trip (and 0.2000 → 0.2016). The round trip adds its own
  noise on top of the perturbation at both levels tested.
- **Conversion error predicts sensitivity** (#1280): across 3,705 real
  tensors, cast error vs solo-projection GEMM damage correlate at Pearson
  0.996 (Spearman 0.80). Ranking tensors by conversion error is a valid
  shortcut for mixed-format assignment.
- **CPU load-time conversion is not competitive** (#1243): ~4,400 s for a
  15B-element model at the measured numpy rate vs ~0.05 s on GPU — it cannot
  even keep pace with NVMe streaming. GPU conversion wins outright.
- **Mid-generation KV conversion has no cliff** (#1216): damage is
  proportional to the converted share (all-FP8 0.0275; half-converted 0.0196 /
  0.0204 depending on which half) — no step at the switch point beyond the
  fraction converted. Blockwise conversion hides under decode trivially
  (#1234: ~0.04 ms per 256-token block vs ~8 ms steps), and halving KV bytes
  doubles the batch/context budget for ~0.0002 ms/token of cast (#1274).

## Remaining cells

- #1242 fused conversion halves the traffic: 2N vs 4N bytes (producer writes
  FP8 directly instead of BF16-out + separate cast pass).
- #1244 disk-cached FP8 reloads bit-identical; quality cannot drift; load
  reads half the bytes.
- #1245 staleness detection: norm tests are weak — their signal runs ~1000×
  below the actual conversion diff (2.4e-6 signal vs 0.008 diff at a 0.1%
  delta). Only a checksum/full compare catches small fine-tune deltas, at a
  full read.
- #1260 partial conversion: arithmetically exact per element, but no lane
  exposes a partial-tensor FP8 op — it must be split into two ops by hand.
- #1261 gradient conversion loses less than weight conversion, as
  hypothesised: the FP8 gradient's error is diluted by the step size into the
  weights, while FP8 weights carry the full 0.026 themselves.
- #1272 single-use matrices: on-the-fly tile conversion wins (2 B/element
  moved vs 3 + the GEMM read); pre-conversion amortises from the second use
  (consistent with CONV fast #1277).
- #1278 convert-during-transpose is theoretically the cheapest site and
  practically poisoned on this stack: the FP8 transpose runs at 0.82 GB/s
  (W23's disease), so the fused site inherits it.
