# AnyChip card 9 — simulator extension results

Staging work in `sim_extension/` (repo untouched). All four previously blocked formats implemented and graded on the same value sets (house+unit 4,006 / weight_small 4,000 / wide 500 / combined 8,506) and metrics (fmtquant.format_metrics) as sim_new_types.py.

Parameter call: registry says posit16 is posit<16,1> — **es=1 used**, not the brief's es=2 fallback. posit8 es=0 per registry.

## Headline (combined 8,506 values, rel RMS error — lower is better)

| format | bits | rel RMS | SNR dB | exact frac | vs incumbent |
|---|---|---|---|---|---|
| posit16 | 16 | 0.000721 | 62.84 | 0.0002351 | bf16 0.001722, fp16 0.0002112 |
| bf16_stochastic | 16 | 0.00251 | 52.01 | 0.0002351 | bf16 RNE 0.001722 |
| posit8 | 8 | 0.6973 | 3.131 | 0.0001176 | fp8_e4m3 0.02643 |
| hif8 | 8 | 0.07093 | 22.98 | 0.0001176 | fp8_e4m3 0.02643 |

## Validation

- **posit8**: ALL PASS — {"decode_1.0": true, "decode_0.5": true, "decode_-1.0": true, "maxpos_closed_form": true, "minpos_closed_form": true, "exhaustive_roundtrip_patterns_failed": 0, "monotonic_in_signed_pattern_order": true, "quantize_monotonic_on_sorted_probes": true, "saturates_to_maxpos_no_inf": true, "nar_is_nan": true}
- **posit16**: ALL PASS — {"decode_1.0": true, "decode_0.5": true, "decode_-1.0": true, "maxpos_closed_form": true, "minpos_closed_form": true, "exhaustive_roundtrip_patterns_failed": 0, "monotonic_in_signed_pattern_order": true, "quantize_monotonic_on_sorted_probes": true, "saturates_to_maxpos_no_inf": true, "nar_is_nan": true}
- **hif8**: ALL PASS — {"spec_table4_known_patterns": true, "nan_pattern_0x80": true, "min_nml_pattern": true, "min_nml_is_2^-15": true, "exhaustive_roundtrip_patterns_failed": 0, "quantize_monotonic_on_sorted_probes": true, "saturates_to_32768": true, "below_min_dml_rounds_to_zero": true}
- **bf16_stochastic**: ALL PASS — {"exact_values_unchanged": true, "outputs_on_bf16_grid": true, "stochastic_up_fraction_for_1.1": 0.79945, "unbiased_within_5sigma": true, "seeded_deterministic": true, "mean_error_1.1_over_20000": -4.296875000088818e-06}

## Per-set rel RMS (new formats)

| format | house+unit | weight_small | wide | combined |
|---|---|---|---|---|
| posit8 | 0.3036 | 0.08924 | 0.6976 | 0.6973 |
| posit16 | 2.87e-05 | 0.0001425 | 0.0007214 | 0.000721 |
| hif8 | 0.03659 | 0.04904 | 0.07096 | 0.07093 |
| bf16_stochastic | 0.001255 | 0.002356 | 0.002561 | 0.00251 |

## Notes / caveats

- HiF8 implemented from the published GCC technical specification + Luo et al. (arXiv:2409.16626), both fetched 2026-12-26 — not from anything in the repo (the registry carries only 'tapered'). Choices: RTN ties-to-even (spec also allows RHA), saturation overflow mode.
- bf16_stochastic single-pass RMS is expectedly worse than RNE bf16 (~1.4x); it is unbiased — validation: P(up) for 1.1 = 0.799 vs theoretical 0.800, mean error over 20,000 draws ≈ -4.30e-06 vs RNE's fixed -0.00625 for that value.
- posit8's minpos is 0.015625 (es=0): weight_small values (sigma 0.05) below ~0.0078 round to zero — visible in its weight_small rel RMS. Its house+unit and combined scores are dominated by saturation: maxpos is only 64, the house set contains 100.0 (error 36, alone contributing RMS 0.57 over that set) and the wide set runs to +/-300. Excluding saturation, its worst house+unit error is 0.062.
- Full per-set metrics, validation detail and incumbent tables: results-sim-extension.json.

What nobody checked: posit/HiF8 *arithmetic* (add/mul/quire) — this grades quantization only, same scope as the original simulator. HiF8 RHA mode and non-saturation overflow mode were not graded (no graded value reaches the overflow boundary; RHA would shift results slightly).
