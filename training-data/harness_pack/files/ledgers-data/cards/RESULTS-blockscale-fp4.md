# Block-scaled fp4 — first grade (SIMULATION-GRADE)

**Simulation-grade until the shader probe runs.** Host quantizer semantics are the ones batches A/B proved bit-exact on GPU, but no shader has executed the blocked form. Joe-side, Dec 26, 2026; repo untouched. Method and provenance: `results-blockscale-fp4.json`.

Question: bare fp4 measured **0.999** rel RMS on real weights (batches A+B) and is forbidden without per-block scales (winners.json). What do per-block scales (32/64/128) actually buy?
Scales: `max_fp32` = ideal max-abs scale; `max_e8m0` = MXFP-style power-of-two scale.

## Real-weight sample (20,480 dequantized real weights, pooled)

| variant | rel RMS | dot rel RMS | SNR dB |
|---|---|---|---|
| fp8_e4m3 bare (reference) | 0.05143 | 0.04598 | 25.78 |
| fp4_e2m1 bare | 1 | 1 | 0 |
| fp4_e2m1 max_fp32 block 32 | 0.1007 | 0.07272 | 19.94 |
| fp4_e2m1 max_fp32 block 64 | 0.1088 | 0.1301 | 19.27 |
| fp4_e2m1 max_fp32 block 128 | 0.116 | 0.09079 | 18.71 |
| fp4_e2m1 max_e8m0 block 32 | 0.1263 | 0.1342 | 17.97 |
| fp4_e2m1 max_e8m0 block 64 | 0.1345 | 0.1304 | 17.42 |
| fp4_e2m1 max_e8m0 block 128 | 0.1463 | 0.08696 | 16.7 |
| fp4_e1m2 bare | 1 | 1 | 0 |
| fp4_e1m2 max_fp32 block 32 | 0.2344 | 0.1892 | 12.6 |
| fp4_e1m2 max_fp32 block 64 | 0.2611 | 0.196 | 11.66 |
| fp4_e1m2 max_fp32 block 128 | 0.2909 | 0.3041 | 10.72 |
| fp4_e1m2 max_e8m0 block 32 | 0.3267 | 0.3349 | 9.717 |
| fp4_e1m2 max_e8m0 block 64 | 0.3668 | 0.3178 | 8.712 |
| fp4_e1m2 max_e8m0 block 128 | 0.4112 | 0.3272 | 7.719 |

## Standard simulator sets (rel RMS)

| set | e2m1 bare | e2m1 max_fp32 b32 | e2m1 max_e8m0 b32 | e1m2 bare | e1m2 max_fp32 b32 | e1m2 max_e8m0 b32 | e4m3 bare |
|---|---|---|---|---|---|---|---|
| house+unit | 0.7967 | 0.07579 | 0.08825 | 0.1629 | 0.1691 | 0.1636 | 0.03659 |
| weight_small | 1 | 0.09958 | 0.1152 | 1 | 0.2037 | 0.3067 | 0.02649 |
| wide | 0.9701 | 0.1046 | 0.1017 | 0.0168 | 0.1469 | 0.2036 | 0.02642 |
| combined_all_8506 | 0.9699 | 0.1034 | 0.1017 | 0.1725 | 0.1489 | 0.2035 | 0.02643 |
| real_q4k_sample | 1 | 0.1002 | 0.1168 | 1 | 0.2016 | 0.2784 | 0.07788 |
| real_q6k_sample | 1 | 0.1008 | 0.1286 | 1 | 0.2419 | 0.3377 | 0.0423 |
| real_pooled_sample | 1 | 0.1007 | 0.1263 | 1 | 0.2344 | 0.3267 | 0.05143 |

## Reading

- Full per-variant numbers (all block sizes, both scale modes, dot grades, SNR, exact fractions): `results-blockscale-fp4.json`.
- Sanity gates passed: bare fp4 reproduces the known collapse on weight_small; an oversize block reduces exactly to the global-scale path; zero blocks stay zero; e8m0 scales are exact powers of two.
- What nobody checked: fp4 arithmetic in this form on hardware; block-16 (NVFP4's shape) and e4m3-valued scales; activation-side grading (weights only here); any tensor beyond the 20,480-value local sample - the blk.10 rerun belongs to the queued PC probe.
