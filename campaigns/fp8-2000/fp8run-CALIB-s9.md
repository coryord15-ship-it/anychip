# CALIB — session-9 capture-based legs (jobs/cap9_analyse.py on the fp8cap3 captures)

Scales are per-tensor amax fits on the named calibration class, applied
to held-out test classes; errors are scaled-cast rel-RMS (E4M3FN).

- **#1035 — math calibration generalises.** Math-fitted scales score
  0.0283 on prose and 0.0287 on code, vs prose's own fit at 0.0259 —
  a ~9% cross-domain tax, and math's fit is the best on math itself
  (0.0243). Full matrix (fit → test): prose {prose 0.0259, code 0.0292,
  math 0.0272, gen 0.0288}; code {0.0289, 0.0261, 0.0263, 0.0277}; math
  {0.0283, 0.0287, 0.0243, 0.0280}; gen {0.0310, 0.0281, 0.0279, 0.0273}.
  Every fit is best or near-best on its own class and within ~20% on
  the others — prompt-class calibration transfer on one model is cheap,
  unlike the cross-domain case of ERR #778 (5.4×).
- **#1036 — language mix in calibration is nearly free until it is
  total.** English (prose) error vs non-English share of the
  calibration pool: 0% → 0.0259, 25% → 0.0261, 50% → 0.0270, 75% →
  0.0286, 100% → 0.0519. Up to three-quarters non-English costs ≤10%;
  a calibration set with NO English in it doubles English error.
- **#1065 — matching deployment proportions does NOT beat a uniform
  mix.** Per-language error under a uniform all-language fit vs an
  English-heavy (70/30) deployment-matched fit: de 0.0267 vs 0.0275,
  fr 0.0265 vs 0.0270, ja 0.0263 vs 0.0271, ru 0.0266 vs 0.0273, zh
  0.0267 vs 0.0271. Uniform wins on every language, by ~3%. Diversity
  of the calibration pool beats proportion-matching.
- **#1086 — own-source calibration wins its own class; generated-text
  scales generalise worst.** From the #1035 matrix: gen-fitted scales
  are best on generated text (0.0273) but the worst of all four fits on
  prose (0.0310 vs 0.0259 own-fit, +20%); prose-fitted scales on
  generated text cost +5% (0.0288 vs 0.0273). Calibrating on the model's
  own output is safe for serving that same output distribution and the
  riskiest choice for human text.
