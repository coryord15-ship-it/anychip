# FP8-2000 CONV family (fast-lane subset, #1201–1277) — session 8

Vehicles: VM numpy conversion simulations (jobs/conv_vm1.py; local E2M1/INT8
quantisers; K-quant cells are structural simulations of block-quantised tensors,
disclosed per cell), PC GPU timing (jobs/conv_gpu1.py). One-way cast baseline on
the weight fixture: e4m3 0.02646.

## Headlines

- **Conversion is idempotent — round trips do not compound.** BF16→FP8→BF16
  error = the one-way error exactly (ratio 1.000) (#1201); the fixed point is
  reached after ONE trip (#1222, #1223); reconverting with a fresh scale changes
  nothing (#1230); the second hop's rounding mode is irrelevant (#1204). All
  conversion loss happens at the first hop, and first-hop truncation is the
  expensive mode (trunc-first chain 0.0513 vs RNE 0.0265).
- **Stochastic rounding loses to RNE for conversion.** SR mean error 0.0375 vs
  RNE 0.0265 across tensors (#1210), and in chains SR accumulates the same bias
  as RNE (−0.000137 vs −0.000129) at higher variance (#1264, #1265). Dithering
  changes nothing either (error 0.0268 vs 0.0265; lag-1 correlation was already
  ~0.001 without it) (#1209, #1229).
- **Detours don't pay.** Via-FP16 (0.026456), via-BF16 for e4m3→e5m2, and the
  protective BF16 detour around a sensitive op (0.2030 vs direct 0.1991) all
  match or lose to the direct path (#1220, #1246, #1247). Via-INT8 actively
  costs (0.0333) (#1221). Block-FP4 as an intermediate is far worse than plain
  FP8 (0.1051) (#1256).
- **Percentile scales fail for conversion too** (p99 → 0.1117, amax → 0.0265,
  #1239) — same lesson as CALIB. But separating the top outliers before
  conversion genuinely works: 0.0130 vs naive 0.0229 on an outlier-spiked tensor
  (#1238), and keeping the worst 1% of elements in BF16 recovers 12% of the
  error (they carry 23.1% of squared error) (#1228).
- **Zero-point offsetting is real — when the data actually sits off zero.**
  One-sided data with a +2 floor: offsetting cuts conversion error 3.2×
  (0.0251 → 0.0079) (#1235, repaired fixture; the first fixture's minimum was
  ~0 and the offset was a no-op, disclosed).
- **Conversion timing is launch-bound, layout-sensitive.** Per-element cost:
  70.6 ns (512-element bias) → 0.056 ns (4096²); below ~512² every conversion
  costs the same ~0.03 ms (#1258, #1241). A transposed layout costs 5× a
  contiguous one (#1218); convert-then-transpose (0.114 ms) beats
  transpose-then-convert (0.609 ms) (#1277). Converting always beats
  recomputing (up to 34× at 4096²) (#1205). Eager conversion wins from the
  second reuse onward (#1273).

## Per-cell verdicts

- #1201 round-trip ratio exactly 1.0 — see headlines.
- #1202 via FP8-then-FP4 0.22128 vs direct FP4 0.22092 — the FP8 hop neither helps nor hurts an FP4 endpoint; FP4 is the loss.
- #1203 convert before reduction 0.02779 vs after 0.02867 (vs MIXED #1110's 0.0279/0.0224 on a different fixture — both agree the difference is small; direction flips with fixture, reported as measured in each).
- #1204 RNE-then-trunc = RNE-RNE exactly; trunc-trunc 0.05127 — first hop decides.
- #1205 convert vs recompute: 256²: 0.0391 vs 0.0554 ms; 1024²: 0.0640 vs 0.5250; 4096²: 0.7301 vs 25.0657 — conversion always wins, gap grows with size.
- #1206 scale in BF16: 0.0264563 vs scale in FP32 0.0264556 — scale precision is free; converting the DATA to BF16 (0.00166) is 16× cheaper in error than any FP8 step.
- #1207 (structural simulation) Q4_K-style → FP8: 0.12155 vs the Q4 damage alone 0.11861; Q8_0-style → FP8: 0.02725 vs Q8 damage 0.00655 — converting Q8 preserves FP8-grade quality; converting Q4 inherits Q4's damage and adds ~0.003.
- #1208 direct vs via-BF16 from Q8-style: 0.027250 vs 0.027299 — the BF16 hop is a wash (structural simulation).
- #1209 dithering: no benefit (see headlines).
- #1210 stochastic rounding: mean worse (0.0375 vs 0.0265), worst worse (0.0377) — SR loses on both axes for conversion.
- #1213 clip before vs after: 0.04742 vs 0.04735, both far worse than no clip (0.02646) at the 99.9 threshold — clipping at this level is pure damage in both orders.
- #1214 round-trip by format: e4m3 weights 0.02646 / acts 0.02646; e5m2 0.05278 / 0.05277 — NO reversal between weights and activations; e5m2 is uniformly ~2× e4m3.
- #1215 magnitude split: the e4m3/e5m2 difference is slightly larger on small values (0.0274/0.0548) than large (0.0257/0.0511) — the formats differ everywhere, a bit more at the small end.
- #1217 KV convert-back: keeping FP8 0.02713 vs convert-back-to-BF16 0.02731 — converting back buys nothing (idempotence) and costs the time.
- #1218 layout: contiguous 0.0971 ms, transposed view 0.4835, strided rows 0.0729, transposed-contiguous 0.4789 — layout reorders conversion cost by 5×.
- #1219 overflow on return: no non-finite outputs at any scale error (FN saturates); a 1000× too-small scale destroys error (0.9934) silently, a 1000× too-large scale is nearly free (0.0272) — scale errors are one-directional.
- #1220 via FP16: 0.0264561 vs direct 0.0264556 — wash.
- #1221 via INT8: 0.03327 vs direct 0.02646 — the INT8 intermediate costs +26%.
- #1222/#1223 fixed point after 1 trip (max change hits exactly 0.0 at trip 1).
- #1224 tiled conversion: tile-256 0.02547 < tile-4096 0.02637 < whole 0.02646 — smaller tiles (finer scales) help slightly and monotonically.
- #1225 per-channel 0.02578 vs per-row 0.02594 vs per-tensor 0.02646 (cast-level, full calibration data) — granularity helps a little at cast level (contrast CALIB #1090's small-sample fragility).
- #1226 dynamic vs fixed scale: 0.026456 vs 0.026474 — dynamic scales buy 0.07% here; fixed calibration scales are fine when the distribution is stationary.
- #1227 smoothing (SmoothQuant-style α=0.5): 0.03773 vs unsmoothed 0.03738 — smoothing made it slightly WORSE on this fixture (the weight side absorbed more error than the activation side shed).
- #1228 worst-1% hybrid: 0.02327 vs 0.02653 (repaired share: worst 1% carry 23.1% of squared error; the first run's share formula was wrong and is not reported).
- #1229 error sign structure: lag-1 correlation 0.0013, mean error −9.8e-6 — conversion error is unbiased white noise; no drift accumulates in reductions.
- #1230 reconversion: identical (0.026456 both) — nothing is recoverable after the first cast.
- #1231 calibration-pass reconversion: 0.026410 vs single 0.026456 — a stream-fitted scale gains 0.2%; the gain is in the scale, not the round trip.
- #1232 consumer-tuned scale: GEMM-best multiplier ×1.25, elementwise-best ×1.6 — the best scale DOES depend on the consumer, by a measurable margin (elementwise error at ×1.0 is 0.0265 vs 0.0264 at ×1.6 — small; GEMM spread is larger, 0.0466→0.0373).
- #1233 embedding NN structure: load-time and runtime conversion both preserve nearest neighbours 100% on this fixture — no difference.
- #1235 zero-point offset: see headlines (repaired).
- #1236 sparse conversion: sparse tensor converts at 0.02633 vs dense 0.02646 — zeros convert exactly; the loss is the dense storage, not the conversion.
- #1237 nonzero-only conversion: identical error (0.026326) — converting only nonzeros preserves everything the whole-tensor conversion does.
- #1238 outlier separation: 0.01301 vs naive 0.02290 — see headlines.
- #1239 percentile scales: p99 0.11168, p99.9 0.04742, p99.99 0.02773, amax 0.02646 — amax wins again.
- #1240 bias conversion: bias-only conversion moves the output by 0.00413 while weight-only conversion moves it 0.02610 — bias error does NOT punch above its weight here (it is added once, not amplified); its own rel error is 0.0262, same as weights.
- #1241 small vs large per-element: 70.6 ns vs 0.056 ns — small-tensor conversion is ~1,260× more expensive per element (launch-bound).
- #1246 protective detour: detour 0.20300 vs direct 0.19915 — the detour loses (the extra casts cost more than the sensitive op gains).
- #1247 e4m3→e5m2: direct 0.06962 vs via-BF16 0.07076 — direct is slightly better; the BF16 detour preserves nothing the direct cast loses.
- #1248 convert-to-e4m3 for the GEMM: 0.06422 vs stay-e5m2 0.07426 — converting activations to e4m3 for compute and back wins by 14%.
- #1249 computed vs stored source: computed (tanh-squashed) 0.01709 vs stored weights 0.02646 — computed activations convert BETTER (bounded range beats heavy tails).
- #1250 OOD generalisation: Gaussian-fitted scale on t(3) data: 0.35525 vs own scale 0.02617 — calibration scales do NOT generalise OOD; this is the largest conversion failure in the family.
- #1251 RoPE order: convert-after-RoPE 0.026578 vs convert-before 0.026298 — converting before rotation is slightly better; rotation after conversion is not free but close.
- #1252 normalised tensors: 0.026967 vs unnormalised 0.026298 — normalisation does NOT lower relative conversion error (the scale adapts; relative error is scale-invariant).
- #1253 probabilities vs logits: converting probabilities preserves top-10 at 98.6% vs logits 91.9%; probability rel error 0.0262 — post-softmax conversion preserves ranking better despite smaller values.
- #1254 post- vs pre-softmax: post 98.6% vs pre 91.9% top-10 agreement — converting after softmax preserves the ranking better.
- #1255 FP4 chain staging: down-only 0.22074, down-then-up 0.21737 — the up-stage re-rounds on a different grid and moved error −1.5% by luck of alignment; the loss is on the way down, the up-stage is noise.
- #1256 block-FP4 intermediate: 0.10511 vs plain-FP8 intermediate 0.02646 — FP4 intermediates destroy; per-block scales do not save them.
- #1257 near-integer via INT8: direct 0.02649, via-INT8 0.02879, INT8 alone 0.00977 — for count-like data INT8 alone is best; using it as a detour to FP8 still loses to direct FP8.
- #1258 break-even: per-element cost falls monotonically (70.6 → 7.9 → 0.26 → 0.056 ns); there is no interior break-even — bigger is always cheaper per element; the fixed ~0.03 ms launch cost is the whole story at small sizes.
- #1262 compounding: weights 0.07659 vs activations 0.07966 after 8 layers — activation conversion compounds slightly faster, both ~3× the single-layer error.
- #1263 drift: mean trajectory wanders within ±0.006 over 16 layers, net drift +0.0022 — no consistent direction; errors random-walk, they don't march.
- #1264 chain bias: RNE −0.000129 vs SR −0.000137 accumulated bias — SR does not reduce bias in chains.
- #1265 mixed modes: uniform SR on activations 0.03710 vs uniform RNE 0.02604 — mixing cannot beat uniform RNE when SR itself is worse.
- #1266 inherited vs recomputed scales (structural simulation): identical 0.027250 — with per-tensor FP8 scales the question collapses; block-scale inheritance would need a block-scaled FP8 consumer, which the dense lanes don't offer.
- #1267 block artefacts (structural simulation): conversion error by position-in-block is flat (0.0191–0.0197 vs overall 0.0194) — no K-quant block-aligned error pattern survives into FP8.
- #1268 master FP32 vs BF16 source: 0.026463 vs 0.026630 — converting from a BF16 checkpoint costs +0.6%; the gap is much smaller than BF16's own rounding (0.00166) would suggest because FP8 error dominates.
- #1273 reuse: eager beats lazy from reuse 2 (0.3228 vs 0.3496 ms at k=2; 1.2106 vs 1.3986 at k=8) — pre-conversion wins as soon as a tensor is reused twice.
- #1275 residual order: add-in-FP8-then-convert 0.026445, convert-the-sum 0.026392, branch-only-FP8 0.026459 — all within noise; the residual stream is not protected by any ordering at this precision.
- #1276 order: convert-first 0.026445 vs add-first-then-BF16 0.001665 — adding in BF16 (not FP8) is what preserves the residual; the FP8 cast of the branch is the damage either way.
- #1277 memory-op adjacency: convert-then-transpose 0.1137 ms vs transpose-then-convert 0.6094 ms — convert BEFORE the memory op (the FP8 tensor is half the bytes to move).
