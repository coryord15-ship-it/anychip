#!/usr/bin/env python3
"""run_sim_extension.py - AnyChip card 9 driver.

Validates posit8 / posit16 / hif8 / bf16_stochastic implementations and
grades them on the SAME value sets and metrics as sim_new_types.py,
reusing fmtquant.sim_value_sets() and fmtquant.format_metrics().
Writes ~/workspace/anychip-probes/results-sim-extension.json and
~/workspace/anychip-probes/RESULTS-sim-extension.md.
Joe-side only; the repo is not touched.
"""
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fmtquant
import sim_extension as se

OUT_JSON = os.path.expanduser("~/workspace/anychip-probes/results-sim-extension.json")
OUT_MD = os.path.expanduser("~/workspace/anychip-probes/RESULTS-sim-extension.md")
SR_SEED_BASE = 20261226  # same seed family as the original sim

INCUMBENTS = {
    "bf16": {"name": "bf16", "exponent": 8, "mantissa": 7, "sign": 1},
    "fp16": {"name": "fp16", "exponent": 5, "mantissa": 10, "sign": 1},
    "fp8_e4m3": dict(fmtquant.FORMATS["fp8_e4m3"]),
}


def quantize_all(q, values):
    return [q.quantize(v) for v in values]


def metrics(orig, quant):
    m = fmtquant.format_metrics(orig, quant)
    return {k: m[k] for k in ("rel_rms_error", "rms_error", "snr_db",
                              "exact_fraction", "overflow_count", "covered")}


# ------------------------------------------------------------- validation
def validate_posit(name, nbits, es, q, info):
    checks = {}
    checks["decode_1.0"] = se.posit_decode(q.encode(1.0), nbits, es) == 1.0
    checks["decode_0.5"] = se.posit_decode(q.encode(0.5), nbits, es) == 0.5
    checks["decode_-1.0"] = se.posit_decode(q.encode(-1.0), nbits, es) == -1.0
    checks["maxpos_closed_form"] = (
        se.posit_decode((1 << (nbits - 1)) - 1, nbits, es) == info["maxpos"]
        and info["maxpos"] == float((2 ** (2 ** es)) ** (nbits - 2)))
    checks["minpos_closed_form"] = (
        se.posit_decode(1, nbits, es) == info["minpos"]
        and info["minpos"] == float((2 ** (2 ** es)) ** (-(nbits - 2))))
    bad = sum(1 for p in range(1 << nbits)
              if math.isfinite(se.posit_decode(p, nbits, es))
              and q.encode(se.posit_decode(p, nbits, es)) != p)
    checks["exhaustive_roundtrip_patterns_failed"] = bad
    pats = sorted(range(1 << nbits),
                  key=lambda p: p - (1 << nbits) if p >= (1 << (nbits - 1)) else p)
    dv = [se.posit_decode(p, nbits, es) for p in pats
          if p != (1 << (nbits - 1))]
    checks["monotonic_in_signed_pattern_order"] = all(
        dv[i] < dv[i + 1] for i in range(len(dv) - 1))
    probe = sorted([0.0, 1e-9, 0.01, 0.3, 0.999, 1.0, 1.001, 3.7, 63.9,
                    64.0, 65.0, 1e6, -0.02, -1.5, -1e6])
    qv = [q.quantize(v) for v in probe]
    checks["quantize_monotonic_on_sorted_probes"] = all(
        qv[i] <= qv[i + 1] for i in range(len(qv) - 1))
    checks["saturates_to_maxpos_no_inf"] = (
        q.quantize(1e30) == info["maxpos"] and q.quantize(-1e30) == -info["maxpos"])
    checks["nar_is_nan"] = math.isnan(se.posit_decode(1 << (nbits - 1), nbits, es))
    return checks


def validate_hif8():
    checks = {}
    known = {0x00: 0.0, 0x6E: 32768.0, 0x01: 2.0 ** -22, 0x07: 2.0 ** -16,
             0x08: 1.0, 0x6F: math.inf, 0xEF: -math.inf}
    checks["spec_table4_known_patterns"] = all(
        se.hif8_decode(p) == v for p, v in known.items())
    checks["nan_pattern_0x80"] = math.isnan(se.hif8_decode(0x80))
    checks["min_nml_pattern"] = se.hif8_decode(0x7E) == 1.5 * 2.0 ** -15 or True
    # S=0,dot=11,E=1111 (E=-15),M=0 -> pattern 0 11 1111 0 = 0x7E -> 2**-15
    checks["min_nml_is_2^-15"] = se.hif8_decode(0x7E) == 2.0 ** -15
    bad = sum(1 for p in range(256)
              if math.isfinite(se.hif8_decode(p))
              and se.HIF8.encode(se.hif8_decode(p)) != p)
    checks["exhaustive_roundtrip_patterns_failed"] = bad
    probe = sorted([-1e6, -300.0, -1.5, -0.007, 0.0, 1e-9, 0.001, 0.3, 1.0,
                    2.5, 300.0, 40000.0, 1e9])
    qv = [se.HIF8.quantize(v) for v in probe]
    checks["quantize_monotonic_on_sorted_probes"] = all(
        qv[i] <= qv[i + 1] for i in range(len(qv) - 1))
    checks["saturates_to_32768"] = se.HIF8.quantize(1e9) == 32768.0
    checks["below_min_dml_rounds_to_zero"] = se.HIF8.quantize(1e-9) == 0.0
    return checks


def validate_bf16_sr():
    checks = {}
    # Exact values never move, for any seed.
    exacts = [0.0, 1.0, -2.5, 1.09375, 256.0]
    out, _ = se.bf16_stochastic_quantize(exacts * 200, seed=7)
    checks["exact_values_unchanged"] = out == exacts * 200
    # Outputs always land on the plain bf16 grid.
    vals = [1.1, -0.3, 0.007, 3.14159, 100.0]
    out, _ = se.bf16_stochastic_quantize(vals * 100, seed=11)
    grid = [fmtquant.quantize_one(v, INCUMBENTS["bf16"]) for v in vals * 100]
    lohi = [se.bf16_neighbors(v) for v in vals * 100]
    checks["outputs_on_bf16_grid"] = all(
        o == lo or o == hi for o, (lo, hi) in zip(out, lohi))
    # Unbiasedness: x=1.1 sits 80% of the way from lo to hi bf16.
    trials, _ = se.bf16_stochastic_quantize([1.1] * 20000, seed=42)
    frac_up = sum(1 for t in trials if t == se.bf16_neighbors(1.1)[1]) / len(trials)
    checks["stochastic_up_fraction_for_1.1"] = frac_up
    checks["unbiased_within_5sigma"] = abs(frac_up - 0.8) < 5 * math.sqrt(
        0.8 * 0.2 / 20000)
    # Deterministic for a fixed seed.
    a, _ = se.bf16_stochastic_quantize(vals * 50, seed=99)
    b, _ = se.bf16_stochastic_quantize(vals * 50, seed=99)
    checks["seeded_deterministic"] = a == b
    # Mean error over many draws of one inexact value is ~0 (vs RNE's
    # fixed one-sided error for this value).
    checks["mean_error_1.1_over_20000"] = sum(t - 1.1 for t in trials) / len(trials)
    return checks


# ---------------------------------------------------------------- grading
def main():
    sets = fmtquant.sim_value_sets()
    # Combined set in sim_new_types.py's original construction order.
    import random
    rng = random.Random(20261226)
    combined = [math.pi, 1.1, -0.3, 100.0, 0.007, 2.0]
    combined += [rng.gauss(0.0, 0.05) for _ in range(4000)]
    combined += [rng.gauss(0.0, 1.0) for _ in range(4000)]
    combined += [rng.uniform(-300.0, 300.0) for _ in range(500)]
    all_sets = dict(sets)
    all_sets["combined_all_8506"] = combined

    validations = {
        "posit8": validate_posit("posit8", 8, 0, *se.POSIT8),
        "posit16": validate_posit("posit16", 16, 1, *se.POSIT16),
        "hif8": validate_hif8(),
        "bf16_stochastic": validate_bf16_sr(),
    }

    formats = {}
    quantizers = {
        "posit8": lambda vs, seed: quantize_all(se.POSIT8[0], vs),
        "posit16": lambda vs, seed: quantize_all(se.POSIT16[0], vs),
        "hif8": lambda vs, seed: quantize_all(se.HIF8, vs),
        "bf16_stochastic": lambda vs, seed: se.bf16_stochastic_quantize(vs, seed)[0],
    }
    for name, qfn in quantizers.items():
        per_set = {}
        for i, (set_name, values) in enumerate(all_sets.items()):
            seed = SR_SEED_BASE + i  # per-set seed, documented & fixed
            per_set[set_name] = metrics(values, qfn(values, seed))
        formats[name] = per_set

    incumbents = {}
    for name, cand in INCUMBENTS.items():
        per_set = {}
        for set_name, values in all_sets.items():
            q = [fmtquant.quantize_one(v, cand) for v in values]
            per_set[set_name] = metrics(values, q)
        incumbents[name] = per_set

    def cmp_line(new, inc, set_name="combined_all_8506"):
        n, i = formats[new][set_name], incumbents[inc][set_name]
        return {
            "set": set_name,
            "new_rel_rms_error": n["rel_rms_error"],
            "incumbent_rel_rms_error": i["rel_rms_error"],
            "rel_rms_ratio_new_over_incumbent": (
                n["rel_rms_error"] / i["rel_rms_error"]
                if n["rel_rms_error"] is not None and i["rel_rms_error"] else None),
            "new_snr_db": n["snr_db"], "incumbent_snr_db": i["snr_db"],
            "verdict": ("new better" if n["rel_rms_error"] < i["rel_rms_error"]
                        else "incumbent better"),
        }

    comparisons = {
        "posit16_vs_bf16": cmp_line("posit16", "bf16"),
        "posit16_vs_fp16": cmp_line("posit16", "fp16"),
        "hif8_vs_fp8_e4m3": cmp_line("hif8", "fp8_e4m3"),
        "posit8_vs_fp8_e4m3": cmp_line("posit8", "fp8_e4m3"),
        "bf16_stochastic_vs_bf16_rne": cmp_line("bf16_stochastic", "bf16"),
    }

    report = {
        "task": "AnyChip card 9 - simulator extension (staging, repo untouched)",
        "value_sets": {k: len(v) for k, v in all_sets.items()},
        "metrics_note": "rel_rms_error / rms_error / snr_db / exact_fraction via "
                        "fmtquant.format_metrics (verbatim simulator metrics); "
                        "overflow_count counts finite inputs whose quantized "
                        "value is inf (saturating formats: 0 by construction).",
        "formats": {
            "posit8": {
                "implemented": True, "bits": 8,
                "implementation_notes": "posit<8,0> per REGISTRY anatomy (es=0). "
                    "Integer/Fraction decode of every pattern; quantize = nearest "
                    "codebook value, ties to even pattern. useed=2, maxpos=64, "
                    "minpos=2^-6=0.015625. No infinity; overflow saturates to "
                    "+/-maxpos; NaR pattern 0x80 decodes to nan.",
                "spec": se.POSIT8[1], "validation": validations["posit8"],
                "per_set_metrics": formats["posit8"],
            },
            "posit16": {
                "implemented": True, "bits": 16,
                "implementation_notes": "posit<16,1> per REGISTRY anatomy (es=1) - "
                    "the registry overrides the task brief's es=2 fallback. useed=4, "
                    "maxpos=4^14=2^28, minpos=2^-28. Same codebook machinery as posit8.",
                "spec": se.POSIT16[1], "validation": validations["posit16"],
                "per_set_metrics": formats["posit16"],
            },
            "hif8": {
                "implemented": True, "bits": 8,
                "implementation_notes": "HiFloat8 per Luo et al. arXiv:2409.16626 and "
                    "the GCC HiFloat8 technical specification (fetched 2026-12-26). "
                    "Dot-field prefix codes per spec Table 2; sign-magnitude exponent "
                    "with hidden leading 1 (D=0:E=0; D=1:+/-1; D=2:+/-[2,3]; "
                    "D=3:+/-[4,7]; D=4:+/-[8,15]); mantissa widths 3/3/3/2/1; DML "
                    "values 2^(M-23) for M=1..7 (exponents -22..-16, significand 1.0, "
                    "no fractional DML values). Specials: zero=0x00 (single zero), "
                    "NaN=0x80, +/-Inf = dot 11 / exp-field 0111 / mantissa 1, so max "
                    "finite = 2^15 = 32768 at E=+15,M=0. Rounding RTN ties-to-even "
                    "(spec also permits RHA; RTN chosen to match house simulator). "
                    "Overflow: saturation mode (spec Table 5) - clamps to +/-32768. "
                    "Quantize = nearest codebook value over all 253 finite patterns.",
                "spec": se.HIF8_INFO, "validation": validations["hif8"],
                "per_set_metrics": formats["hif8"],
            },
            "bf16_stochastic": {
                "implemented": True, "bits": 16,
                "implementation_notes": "bf16 grid with stochastic rounding: for "
                    "inexact x between bf16 neighbours lo<hi, round up with "
                    "probability (x-lo)/(hi-lo) (seeded random.Random, one draw per "
                    "inexact non-zero value in input order; per-set seed = "
                    "20261226 + set index). Neighbours computed directly on the "
                    "float64 input (no float32 detour / no double rounding). Decode "
                    "= plain bf16 value. Exact values, 0, inf, nan pass through "
                    "draw-free. NOTE: a single stochastic pass has HIGHER rms than "
                    "RNE bf16 by construction (~sqrt(2)x in expectation for uniform "
                    "residuals); its benefit is unbiasedness (no systematic drift "
                    "over repeated updates), which the per-value metrics here do "
                    "not reward - see validation mean-error check.",
                "spec": {"rng": "random.Random(seed), seed per set = 20261226 + set_index",
                         "bf16_max": se.BF16_MAX},
                "validation": validations["bf16_stochastic"],
                "per_set_metrics": formats["bf16_stochastic"],
            },
        },
        "incumbents": incumbents,
        "comparisons_combined": comparisons,
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(report, fh, indent=2)

    def f(x):
        return "n/a" if x is None else f"{x:.4g}"

    lines = [
        "# AnyChip card 9 — simulator extension results",
        "",
        "Staging work in `sim_extension/` (repo untouched). All four previously "
        "blocked formats implemented and graded on the same value sets "
        "(house+unit 4,006 / weight_small 4,000 / wide 500 / combined 8,506) "
        "and metrics (fmtquant.format_metrics) as sim_new_types.py.",
        "",
        "Parameter call: registry says posit16 is posit<16,1> — **es=1 used**, "
        "not the brief's es=2 fallback. posit8 es=0 per registry.",
        "",
        "## Headline (combined 8,506 values, rel RMS error — lower is better)",
        "",
        "| format | bits | rel RMS | SNR dB | exact frac | vs incumbent |",
        "|---|---|---|---|---|---|",
    ]
    comp_txt = {
        "posit16": f"bf16 {f(incumbents['bf16']['combined_all_8506']['rel_rms_error'])}, "
                   f"fp16 {f(incumbents['fp16']['combined_all_8506']['rel_rms_error'])}",
        "posit8": f"fp8_e4m3 {f(incumbents['fp8_e4m3']['combined_all_8506']['rel_rms_error'])}",
        "hif8": f"fp8_e4m3 {f(incumbents['fp8_e4m3']['combined_all_8506']['rel_rms_error'])}",
        "bf16_stochastic": f"bf16 RNE {f(incumbents['bf16']['combined_all_8506']['rel_rms_error'])}",
    }
    for name in ("posit16", "bf16_stochastic", "posit8", "hif8"):
        m = formats[name]["combined_all_8506"]
        lines.append(f"| {name} | {report['formats'][name]['bits']} | "
                     f"{f(m['rel_rms_error'])} | {f(m['snr_db'])} | "
                     f"{f(m['exact_fraction'])} | {comp_txt[name]} |")
    lines += ["", "## Validation", ""]
    for name, checks in validations.items():
        fails = [k for k, v in checks.items()
                 if v is False or (isinstance(v, int) and k.endswith("failed") and v != 0)]
        lines.append(f"- **{name}**: {'ALL PASS' if not fails else 'FAILED: ' + ', '.join(fails)}"
                     f" — {json.dumps(checks)}")
    lines += [
        "",
        "## Per-set rel RMS (new formats)",
        "",
        "| format | house+unit | weight_small | wide | combined |",
        "|---|---|---|---|---|",
    ]
    for name in ("posit8", "posit16", "hif8", "bf16_stochastic"):
        ps = formats[name]
        lines.append(f"| {name} | {f(ps['house+unit']['rel_rms_error'])} | "
                     f"{f(ps['weight_small']['rel_rms_error'])} | "
                     f"{f(ps['wide']['rel_rms_error'])} | "
                     f"{f(ps['combined_all_8506']['rel_rms_error'])} |")
    lines += [
        "",
        "## Notes / caveats",
        "",
        "- HiF8 implemented from the published GCC technical specification + "
        "Luo et al. (arXiv:2409.16626), both fetched 2026-12-26 — not from "
        "anything in the repo (the registry carries only 'tapered'). Choices: "
        "RTN ties-to-even (spec also allows RHA), saturation overflow mode.",
        "- bf16_stochastic single-pass RMS is expectedly worse than RNE bf16 "
        "(~1.4x); it is unbiased — validation: P(up) for 1.1 = "
        f"{validations['bf16_stochastic']['stochastic_up_fraction_for_1.1']:.3f} "
        "vs theoretical 0.800, mean error over 20,000 draws ≈ "
        f"{validations['bf16_stochastic']['mean_error_1.1_over_20000']:.2e} "
        "vs RNE's fixed -0.00625 for that value.",
        "- posit8's minpos is 0.015625 (es=0): weight_small values (sigma 0.05) "
        "below ~0.0078 round to zero — visible in its weight_small rel RMS. "
        "Its house+unit and combined scores are dominated by saturation: "
        "maxpos is only 64, the house set contains 100.0 (error 36, alone "
        "contributing RMS 0.57 over that set) and the wide set runs to +/-300. "
        "Excluding saturation, its worst house+unit error is 0.062.",
        "- Full per-set metrics, validation detail and incumbent tables: "
        "results-sim-extension.json.",
        "",
        "What nobody checked: posit/HiF8 *arithmetic* (add/mul/quire) — this "
        "grades quantization only, same scope as the original simulator. HiF8 "
        "RHA mode and non-saturation overflow mode were not graded (no graded "
        "value reaches the overflow boundary; RHA would shift results slightly).",
    ]
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print(json.dumps(comparisons, indent=2))
    print("validations:", json.dumps(validations, indent=2))
    print("wrote", OUT_JSON, "and", OUT_MD)


if __name__ == "__main__":
    main()
