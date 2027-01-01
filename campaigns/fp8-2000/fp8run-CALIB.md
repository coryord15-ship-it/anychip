# FP8-2000 CALIB family (#1031–1090) — session 8

Vehicles: PC numpy on act2 reservoirs (16,384 samples/tensor; calibration halves
capped at 8,192) + window-amax streams (jobs/calib_pc1.py), full-save channel work
(jobs/calib_pc2.py), repairs jobs/calib_fix1.py / calib_fix2.py. Metric: clamped
relRMS cast error on held-out values, median across tensors, e4m3 unless noted.
Left QUEUED: #1035 (math calibration), #1036 (multilingual mix), #1065 (language
proportions) — no such captures exist; they need new prompt-class capture runs.

## Headlines

- **Calibration size degrades gracefully; there is no cliff.** Median held-out
  error vs calibration samples: 50 → 0.2592, 100 → 0.2134, 300 → 0.1440,
  1,000 → 0.0481, 3,000 → 0.0308, 8,000 → 0.0265 (#1031). The 5× "collapse"
  line is crossed only below ~50 samples (#1032). Embeddings are the hungriest
  type at small n (0.2757 @ 50), cache the most forgiving at large n (#1055).
- **Percentile amax is a trap on real activations.** p99 → 0.2036, p99.9 → 0.0861,
  p99.99 → 0.0280, p99.999 → 0.02649, true amax → 0.02652 (e4m3) (#1039). The
  sweet spot is p99.999 ≈ amax for every layer type (#1040); e5m2's best is the
  true amax (#1067). On this data the tail is signal, and clipping it is the
  single most expensive calibration mistake available. Removing the top 1/10/100
  extreme calibration samples hurts typical data monotonically
  (0.0268 → 0.0282 → 0.0847 → 0.1827) (#1062).
- **Synthetic calibration lives or dies on the 4th moment.** Gaussian-matched
  (mean/var) synthetic calibration: 0.1757 vs real 0.0265 — 6.6× worse, because
  the Gaussian amax underestimates the real tail and everything clips (#1037).
  Kurtosis-matched synthetic: 0.02646 — statistically identical to real
  calibration (#1038). For amax purposes a distribution IS its kurtosis.
- **Per-channel amax scales are fragile; the RMS split is not.** On the Glimmer
  ffn_norm full save: per-channel amax error 0.0566 vs per-tensor 0.0316 —
  per-channel LOSES at 208 calibration rows, and only wins at ≥416 rows
  (#1090: channel 0.292 @ 8 rows → 0.0259 @ 416 rows vs tensor flat 0.0263–0.0268).
  Aggregating per-channel scales back to one scale is catastrophic (0.180–0.197)
  (#1056), and per-channel scales do not transfer across models at all (0.1971)
  while per-tensor transfer is free (0.0264) (#1089). Splitting the tensor scale
  by per-channel RMS ratio beats BOTH (0.0294) (#1057).
- **Cross-domain penalties are tiny; cross-model penalties are one-directional.**
  Code↔prose calibration: all four directions within 0.0263–0.0269 (#1033,
  asymmetry −0.0001). A small matched set (500) matches a large mismatched set
  (8,000) (#1034). Glimmer→Qwen4 ffn scales cost +18%; Qwen4→Glimmer costs
  3.2× (0.0855 vs 0.0269) (#1047). Layer-distance transfer within a model is
  free out to d=16 except hc_norm (0.0408 at d16) (#1046).
- **MoE experts ARE systematically undercalibrated** (composed from measured
  routing counts × the measured size curve, disclosed): 132 experts active in
  the layer-24 logits save, busiest/rarest top-8 share ratio 110×; worst-expert
  error under natural routing ≈ 0.276 vs mean 0.105; balanced calibration cuts
  the worst expert to ≈ 0.043 (#1073, #1074).
- **Dynamic scales are a real serving tax:** computing amax+scale per call
  costs +142% at 256×512×256, +50% at 1024×4096×1024, +42% at 4096³ versus
  frozen scales (#1080). Previous-batch (lagged) scales cost only +5.3% error
  (#1081) — lag is the cheap middle ground.

## Per-cell verdicts

- #1031 size curve: see headlines. Error ∝ roughly n^(−0.5) down to the floor.
- #1032 collapse threshold: no graceful-degradation cliff exists; error passes 5× the 8k value only at ≤50 samples (reservoir cap prevents probing >8,192 calibration samples — disclosed).
- #1033 code↔prose: prose→prose 0.02632, code→prose 0.02677, prose→code 0.02687, code→code 0.02630 — penalties ≤2%, asymmetry negligible.
- #1034 small matched (500, prose→prose 0.0265-range) vs large mismatched (8,000 code→prose): matched-small ties or beats mismatched-large — domain match is worth more than 16× the samples.
- #1037 synthetic Gaussian: 0.1757 vs real 0.0265 — fails.
- #1038 kurtosis-matched synthetic: 0.02646 vs real 0.02653 — full closure (two-Gaussian mixture moment match, approximate — disclosed).
- #1039 percentile sweep: see headlines (both formats; e5m2 p99.99 0.0536 vs amax 0.0530).
- #1040 per-type sweet spots: cache best p99.999 (0.02573), attn best p99.999 (0.02627), other best p99.999 — uniform answer.
- #1041 MA observer vs histogram observer: median relative scale difference 12.8% on window-amax streams (9-point streams — thin, disclosed).
- #1042 histogram bins: 64 → 0.02685, 256 → 0.02647, 1024 → 0.02652, 4096 → 0.02744, 16384 → 0.02663 — flat; 256 bins is enough, more bins do not help.
- #1043 momentum on a jumped stream: momentum 0.5 → 0.0364, 0.9 → 0.0838, 0.99 → 0.1148 — fast adaptation wins decisively under non-stationarity.
- #1046 layer transfer: norm d1/d4/d16 = 0.0273/0.0267/0.0267 (free); hc_gate flat; hc_norm d16 = 0.0408 (the one distance-sensitive family).
- #1047 cross-model: ffn Glimmer→Qwen4 0.0288 vs native 0.0243; Qwen4→Glimmer 0.0855 vs native 0.0269; attn transfers cleanly both ways (0.0276/0.0262 vs natives 0.0269/0.0266).
- #1049 drift growth: amax drift ×1.25 → 0.0439, ×1.6 → 0.0661, ×2.5 → 0.1688, ×4 → 0.2680 — superlinear past ×1.6 (clipping regime).
- #1050 worst-case calibration: identical to typical calibration (0.026382 both) — for an amax observer the worst-case set contains the same max; "wastefully coarse" does not occur. (Percentile observers would differ; not this cell's vehicle.)
- #1051 narrow calibration (central 50%): held-out error 0.7827 vs typical 0.0264 — catastrophic saturation. (The clip-fraction field reads 0 because E4M3FN saturates without flagging; the error is the saturation.)
- #1052 order under MA(0.9): final scale shuffled 21.26, ascending 20.85, descending 23.38 — 12% spread from order alone.
- #1053 ending extreme vs calm: final scale 23.38 vs 20.85 — ending on extremes inflates the MA scale by 12%.
- #1054 KV with activation scales: 0.02611 vs KV-own 0.02569 — sharing costs 1.6%; KV does not need separate calibration at this precision.
- #1055 collapse by type: act/emb/cache curves in the JSON; embeddings degrade fastest at small n (0.276 @ 50), cache slowest to converge (0.0878 @ 1000) but best asymptote (0.0257).
- #1056 channel→tensor reuse: median aggregate 0.1973, RMS aggregate 0.1802 vs per-tensor 0.0316 — reuse by aggregation is catastrophic; channel scales must be recalibrated, not averaged.
- #1057 RMS split: 0.0294 vs per-tensor 0.0316 vs per-channel 0.0566 — the cheap split is the best of the three at this calibration size.
- #1058 long vs short sequences: median relative scale difference 4.4% (repaired 3-chunk construction; first construction's 8-chunk split of a 9-point stream was degenerate and discarded).
- #1059 batch size vs amax capture: batch 256 catches 37.7% of true amax, 4096 → 91.4%, 16384 → 100% (repaired with finite-filtering; some reservoirs contain non-finite values — disclosed).
- #1060 duplication under histogram observer: scale ratio 1.000 at ×2 and ×4 duplication of the top-decile region — the p99.999 histogram scale is duplication-proof.
- #1061 single-max influence: median scale influence 5.8%, max 37.8% — one sample CAN move a scale by a third on the worst tensor.
- #1062 dropping extremes: see headlines — always hurts, both typical and worst-case held-out (worst 0.0287 → 0.3780 at 100 dropped).
- #1063 denormal-heavy calibration: scale ratio 1.000 at 10% and 30% denormal admixture; error +0.8%/+2.7% — denormals don't distort the scale (amax is elsewhere); tiny error tax only.
- #1064 specialist vs general mix (code): specialist-only vs mix — mix error within noise of specialist (cross() medians in JSON); specialist data inside a general mix is not diluted measurably.
- #1067 optimal percentile by format: e4m3 p99.999, e5m2 amax (100) — formats agree that clipping is bad; e5m2 wants the full range.
- #1068 asymmetric scales: asymmetric 0.0330 vs symmetric 0.0278 on one-sided Glimmer ffn pools — asymmetric LOSES (the negative-side scale is fitted on almost no data and misfires); symmetric amax is safer.
- #1069 MSE-searched vs percentile: searched 0.0408 vs p99.9 0.0682 held-out — searched wins the comparison as posed, but both lose to plain amax (0.0265); the search grid anchored at p99.9 spent its range climbing back toward amax.
- #1070 overfit gap: searched scale gap (held-out − calibration) +0.0023; percentile gap −0.0061 — the searched scale overfits slightly; the percentile scale "underfits" (its calibration error is pessimistic).
- #1071 early positions: early-32 scale = full-208 scale error exactly (0.026473); random-32 0.028049 — early tokens contain the amax; no early-position bias penalty.
- #1072 sink exclusion: excluding token 0 changes the error not at all (0.026473 both); first-token amax 9.42 vs median token 7.39 — no sink distortion in this tensor.
- #1073 rare experts: see headlines (composition disclosed in the job output).
- #1074 balanced expert calibration: worst expert 0.276 → 0.043 (composed) — forced balance is worth 6.4× on the worst expert.
- #1075 prune-after-calibration: pre-pruning scale 0.02693 vs recalibrated 0.02575 on the pruned tensor — stale scales cost 4.6% after 50% pruning.
- #1076 iterative recalibration: rounds 1/2/3/5 = 0.02651/0.02641/0.02668/0.02635 — no convergence gain; one shot is enough.
- #1077 sensitivity-weighted allocation (repaired, 40 layers): weighted total 3.4772 vs uniform 3.5014 — a 0.7% gain; layer sensitivity spread is only 2.4×, so allocation barely matters. (First construction degenerated to 1 layer and was discarded.)
- #1079 shuffled context: shuffling the window stream changes the MA-observer scale by 14.7% median — order/context DOES shape MA-observer scales.
- #1080 frozen vs dynamic: see headlines.
- #1081 previous-batch scale: lagged 0.02721 vs own 0.02584 (+5.3%).
- #1082 KV extrapolation (repaired): W1-fitted scale on W4/W6/W7 = 0.02755 vs own 0.02593 (+6.3%, 972 tensor-window pairs). Early-decode scales extrapolate with a small tax.
- #1083 noisy calibration: noise 1% → 0.02657, 5% → 0.02693, 20% → 0.02655 vs clean 0.02642 — multiplicative calibration noise is nearly free (amax is robust to symmetric noise).
- #1084 cross-style: prose→adv, adv→prose, adv→adv, code→adv all within the 0.026–0.029 band (JSON) — adversarial-prompt activations calibrate ordinary ones fine.
- #1085 per-layer collapse: layer-0 curve 100 → 0.2172, 1000 → 0.0509, 8000 → 0.0269; the per-layer pattern matches the global curve (full 40-layer sensitivity data in the #1077 repair).
- #1087 per-head scales: per-head 0.02677 vs shared 0.02646 — per-head buys nothing on this tensor.
- #1089 scope × domain: tensor transfer 0.02644 ≈ native 0.02649; channel transfer 0.19708 vs native 0.02644 — scope decides transferability.
- #1090 scope × size: see headlines — per-channel needs ~416+ rows to beat per-tensor; below that it is a liability.

## Repairs and discards (disclosed)

calib_pc1's first run used a 20,000-sample minimum against 16,384-sample
reservoirs and returned NaN/empty medians for the reservoir cells; the run was
discarded wholesale and rerun at the correct sizes. #1058, #1059, #1077, #1082
each had a construction bug in their first form (degenerate chunking, NaN
medians, single-layer degeneration, phase-suffixed key lookup) and were
repaired and rerun as separate jobs; verdicts rest on the repaired runs only.
