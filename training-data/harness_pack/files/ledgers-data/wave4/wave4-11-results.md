# AnyChip wave 4 — #11 Distribution fingerprint (Dec 31, 2026)

**Verdict: DEAD as a validated predictor on the data that exists — and the
data is THIN in a specific, fixable way.** Honest nested leave-one-class-out
accuracy **5/7 = 0.714**, which is *below* the always-pick-the-global-winner
baseline **6/7 = 0.857**. The fingerprint adds **−1** held-out classes over
doing nothing. Code: `wave4/fingerprint.py`.

## Method and data used

Classes = every data class with a recorded end-to-end format grade whose
sample could be fingerprinted from this VM:

| Class | Sample | Winner (recorded grade) |
|---|---|---|
| albedo_hair | REAL file on VM, centre 512×512 | int8 (ΔE 0.30 vs fp8_e4m3 3.93) |
| albedo_dock | REAL file on VM, centre 512×512 | int8 (ΔE 0.27 vs 2.89) |
| normal_terrain | REAL heightfield on VM → Sobel normals | int8 (0.125° vs 0.766° mean) |
| normal_relief | synthetic fBm, regenerated with the grade's own seed/code | int8 |
| normal_steep | same fBm, strength 14 | int8 |
| lightmap_narrow | synthetic bake, regenerated with the grade's own code | int8 (rel RMS 0.0039 vs 0.0262) |
| weights_real_qwen4 | **sample NOT on this VM** (GGUF is on Cory's PC) | fp8_e4m3 (rel RMS 0.0294) |

Fingerprints (mean, std, range, range/std, excess kurtosis, 3σ-outlier
fraction, near-zero fraction, 256-bin entropy, maxabs/medianabs) were
computed per class from the samples. The weights class enters
with *only* the stats `RESULTS-B.md` recorded (mean −0.00002, std 0.0272,
range [−0.511, 0.610]). Its kurtosis, outlier fraction, entropy and
near-zero fraction **were never recorded anywhere** — so only 3 of the 8
fingerprint features (std, range/std, signed) exist for every class, and
the predictor search was restricted to those.

Predictor: exhaustive single-feature threshold rules, evaluated by
**nested** LOCO — for each held-out class, the rule search is re-run on
the remaining classes only. (The best rule selected on all 7 classes —
`range/std ≤ 38.74 → int8` — scores a flattering 7/7, but that is
selection leakage: its threshold sits in the gap between two single
points, normal_terrain 36.26 and weights 41.21. It is reported here only
to be disowned.)

## Headline numbers

- Nested LOCO: **5/7 = 0.714** vs baseline **6/7 = 0.857** → **−1 class**.
- The two misses are the two informative ones: hold out the weights class
  and the remaining six classes are all int8, so no rule can learn that a
  non-int8 winner exists; hold out normal_terrain and the re-searched
  threshold lands where terrain (36.26) falls on the fp8 side.
- The class balance is the deeper problem: 6 of 7 classes share one
  winner. There is exactly **one** non-int8 example in the entire graded
  record available on this VM, and it is the one class whose fingerprint
  is mostly unrecorded.

## What is missing (exactly)

1. **The weight tensor's fingerprint stats.** The Qwen4 gate tensor
   (4,199,936 values) was dequantized and graded on the PC; only
   mean/std/range made it into the record. Kurtosis, outlier fraction,
   entropy, near-zero fraction for the single most important class would
   need a PC-side stats pass over the GGUF (or a saved sample on this VM).
2. **More classes with non-int8 winners.** The synthetic sim sets that
   crowned e3m4 (house+unit) and e5m2 (wide ±300) exist only as prose
   descriptions in `RESULTS-B.md` — no values on this VM, so they cannot
   be fingerprinted. The Glimmer holdout/probe logs cannot help either:
   they grade *one* recipe (rel-L2 ≈ 0.150 flat across all 31 probed
   tensors) against Q4_K_M on perplexity — there is no per-format winner
   per tensor class in that data at all.
3. **A second weight-class model.** Every weight grade rests on Qwen4
   tensors (queue #12, the Glimmer transfer grade, is still parked), so
   "weights" is one distribution, not a class of distributions.

With (1) and the sim-set values saved, the same code re-runs unchanged;
the honest expectation from the terrain/weights near-tie on range/std
(36.3 vs 41.2) is that cheap stats will still struggle to separate
normals from weights — but that is a measurement to make, not a guess
to ship. Until then: full grading stays the honest price, which is the
outcome the queue entry itself pre-registered as a valid result.
