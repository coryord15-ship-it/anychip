#!/usr/bin/env python3
"""run_blockscale_fp4.py - first grade of per-block-scaled fp4.

SIMULATION-GRADE ONLY. Host-side quantizer semantics identical to the
ones the Vulkan harness was proven bit-exact against (fmtquant), but
no shader has run this blocked form yet - the PC probe is a separate,
queued test. Joe-side only; the repo is not touched.

Value sets:
  - the simulator's standard sets (house+unit / weight_small / wide /
    combined 8,506), constructed exactly as sim_new_types.py built them;
  - a REAL-weight sample saved locally: vulkan_batchA/q4k_blk.bin and
    q6k_blk.bin (40 raw K-quant blocks each, saved during the Dec 26
    batch A/B harness work; the tensor identity was not recorded in the
    files). Dequantized locally with gguf.py's twice-written,
    cross-verified dequantizers: 10,240 + 10,240 real weights. This is
    a real-weight sample, NOT the blk.10 grade tensor (that tensor's
    4.2M values live on the PC; only its metrics were saved).

Writes ~/workspace/anychip-probes/results-blockscale-fp4.json and
~/workspace/anychip-probes/RESULTS-blockscale-fp4.md.
"""
import json
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.expanduser("~/workspace/anychip-probes/vulkan_batchA"))

import fmtquant
import blockscale_fp4 as bsf
import gguf

OUT_JSON = os.path.expanduser("~/workspace/anychip-probes/results-blockscale-fp4.json")
OUT_MD = os.path.expanduser("~/workspace/anychip-probes/RESULTS-blockscale-fp4.md")

FP4 = ["fp4_e2m1", "fp4_e1m2"]
BLOCKS = [32, 64, 128]
MODES = ["max_fp32", "max_e8m0"]


def build_sets():
    sets = dict(fmtquant.sim_value_sets())
    import random
    rng = random.Random(20261226)
    combined = [math.pi, 1.1, -0.3, 100.0, 0.007, 2.0]
    combined += [rng.gauss(0.0, 0.05) for _ in range(4000)]
    combined += [rng.gauss(0.0, 1.0) for _ in range(4000)]
    combined += [rng.uniform(-300.0, 300.0) for _ in range(500)]
    sets["combined_all_8506"] = combined

    vb = os.path.expanduser("~/workspace/anychip-probes/vulkan_batchA")
    q4 = gguf.dequant_q4_k(open(os.path.join(vb, "q4k_blk.bin"), "rb").read(), 40 * 256)
    q6 = gguf.dequant_q6_k(open(os.path.join(vb, "q6k_blk.bin"), "rb").read(), 40 * 256)
    sets["real_q4k_sample"] = [float(x) for x in q4]
    sets["real_q6k_sample"] = [float(x) for x in q6]
    sets["real_pooled_sample"] = sets["real_q4k_sample"] + sets["real_q6k_sample"]
    return sets


def sanity(sets):
    checks = {}
    ws = sets["weight_small"]
    bare = bsf.grade(ws, fmtquant.FORMATS["fp4_e2m1"])
    checks["bare_fp4_weight_small_collapses_gt_0.9"] = bare["rel_rms_error"] > 0.9
    # block >= n must equal one global max-scale pass
    v = np.array(sets["weight_small"][:1000])
    cand = fmtquant.FORMATS["fp4_e2m1"]
    qb, _ = bsf.quantize_blockscaled(v, cand, 4096, "max_fp32")
    s = np.max(np.abs(v)) / fmtquant.max_finite(cand)
    qg = fmtquant.quantize_array_np(v / s, cand) * s
    checks["oversize_block_equals_global_scale"] = bool(np.array_equal(qb, qg))
    # zero blocks and exact zeros survive
    z = np.zeros(257)
    qz, _ = bsf.quantize_blockscaled(z, cand, 32, "max_e8m0")
    checks["zero_blocks_stay_zero"] = bool(np.all(qz == 0.0))
    # e8m0 scales are powers of two
    _, sc = bsf.quantize_blockscaled(np.array(sets["real_pooled_sample"]),
                                     cand, 32, "max_e8m0")
    nz = sc[sc > 0]
    checks["e8m0_scales_are_powers_of_two"] = bool(
        np.all(np.log2(nz) == np.round(np.log2(nz))))
    return checks


def main():
    sets = build_sets()
    checks = sanity(sets)
    print("sanity:", json.dumps(checks))
    assert all(checks.values()), "sanity gate failed - harness bug, not a result"

    results = {}
    for set_name, values in sets.items():
        entry = {}
        entry["bare_fp8_e4m3"] = bsf.grade(values, fmtquant.FORMATS["fp8_e4m3"])
        for fname in FP4:
            cand = fmtquant.FORMATS[fname]
            entry[fname + "|bare"] = bsf.grade(values, cand)
            for mode in MODES:
                for b in BLOCKS:
                    entry[f"{fname}|{mode}|b{b}"] = bsf.grade(values, cand, b, mode)
        results[set_name] = entry

    stats = {k: {"n": len(v), "std": float(np.std(v)),
                 "max_abs": float(np.max(np.abs(v)))} for k, v in sets.items()}
    report = {
        "task": "Block-scaled fp4 first grade (SIMULATION-GRADE, Joe-side)",
        "grade_label": "simulation-grade until the shader probe runs",
        "method": "per-block scale s = max|block|/max_finite (max_fp32) or "
                  "the next power of two above it (max_e8m0, MXFP-style); "
                  "values/s quantized with fmtquant.quantize_array_np, the "
                  "numpy twin of the quantizer the Vulkan harness matched "
                  "bit-exactly. Metrics: fmtquant.format_metrics + dot_rel_rms "
                  "(8 seeded unit-gaussian activation draws, fp64 anchor).",
        "real_sample_provenance": "vulkan_batchA/q4k_blk.bin + q6k_blk.bin: 40 raw "
                  "K-quant blocks each saved locally during Dec 26 batch A/B "
                  "harness work, tensor identity not recorded; dequantized "
                  "locally with gguf.py (vectorized dequantizers, cross-verified "
                  "against scalar twins during batch A). 20,480 real weights. "
                  "NOT the blk.10 grade tensor.",
        "sanity": checks,
        "set_stats": stats,
        "results": results,
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(report, fh, indent=2)

    def f(x):
        return "n/a" if x is None else f"{x:.4g}"

    lines = [
        "# Block-scaled fp4 — first grade (SIMULATION-GRADE)",
        "",
        "**Simulation-grade until the shader probe runs.** Host quantizer "
        "semantics are the ones batches A/B proved bit-exact on GPU, but no "
        "shader has executed the blocked form. Joe-side, Dec 26, 2026; repo "
        "untouched. Method and provenance: `results-blockscale-fp4.json`.",
        "",
        "Question: bare fp4 measured **0.999** rel RMS on real weights "
        "(batches A+B) and is forbidden without per-block scales "
        "(winners.json). What do per-block scales (32/64/128) actually buy?",
        "Scales: `max_fp32` = ideal max-abs scale; `max_e8m0` = MXFP-style "
        "power-of-two scale.",
        "",
        "## Real-weight sample (20,480 dequantized real weights, pooled)",
        "",
        "| variant | rel RMS | dot rel RMS | SNR dB |",
        "|---|---|---|---|",
    ]
    rp = results["real_pooled_sample"]
    lines.append(f"| fp8_e4m3 bare (reference) | {f(rp['bare_fp8_e4m3']['rel_rms_error'])} | "
                 f"{f(rp['bare_fp8_e4m3']['dot_rel_rms'])} | {f(rp['bare_fp8_e4m3']['snr_db'])} |")
    for fname in FP4:
        lines.append(f"| {fname} bare | {f(rp[fname + '|bare']['rel_rms_error'])} | "
                     f"{f(rp[fname + '|bare']['dot_rel_rms'])} | {f(rp[fname + '|bare']['snr_db'])} |")
        for mode in MODES:
            for b in BLOCKS:
                m = rp[f"{fname}|{mode}|b{b}"]
                lines.append(f"| {fname} {mode} block {b} | {f(m['rel_rms_error'])} | "
                             f"{f(m['dot_rel_rms'])} | {f(m['snr_db'])} |")
    lines += ["", "## Standard simulator sets (rel RMS)", "",
              "| set | e2m1 bare | e2m1 max_fp32 b32 | e2m1 max_e8m0 b32 | "
              "e1m2 bare | e1m2 max_fp32 b32 | e1m2 max_e8m0 b32 | e4m3 bare |",
              "|---|---|---|---|---|---|---|---|"]
    for set_name in ("house+unit", "weight_small", "wide", "combined_all_8506",
                     "real_q4k_sample", "real_q6k_sample", "real_pooled_sample"):
        e = results[set_name]
        lines.append(
            f"| {set_name} | {f(e['fp4_e2m1|bare']['rel_rms_error'])} | "
            f"{f(e['fp4_e2m1|max_fp32|b32']['rel_rms_error'])} | "
            f"{f(e['fp4_e2m1|max_e8m0|b32']['rel_rms_error'])} | "
            f"{f(e['fp4_e1m2|bare']['rel_rms_error'])} | "
            f"{f(e['fp4_e1m2|max_fp32|b32']['rel_rms_error'])} | "
            f"{f(e['fp4_e1m2|max_e8m0|b32']['rel_rms_error'])} | "
            f"{f(e['bare_fp8_e4m3']['rel_rms_error'])} |")
    lines += [
        "",
        "## Reading",
        "",
        "- Full per-variant numbers (all block sizes, both scale modes, dot "
        "grades, SNR, exact fractions): `results-blockscale-fp4.json`.",
        "- Sanity gates passed: bare fp4 reproduces the known collapse on "
        "weight_small; an oversize block reduces exactly to the global-scale "
        "path; zero blocks stay zero; e8m0 scales are exact powers of two.",
        "- What nobody checked: fp4 arithmetic in this form on hardware; "
        "block-16 (NVFP4's shape) and e4m3-valued scales; activation-side "
        "grading (weights only here); any tensor beyond the 20,480-value "
        "local sample - the blk.10 rerun belongs to the queued PC probe.",
    ]
    with open(OUT_MD, "w") as fh:
        fh.write("\n".join(lines) + "\n")
    print("wrote", OUT_JSON, "and", OUT_MD)
    print(json.dumps({k: {kk: (round(vv['rel_rms_error'], 4) if isinstance(vv, dict)
                               and vv.get('rel_rms_error') is not None else vv)
                           for kk, vv in list(v.items())[:4]}
                      for k, v in results.items()}, indent=1)[:1200])


if __name__ == "__main__":
    main()
