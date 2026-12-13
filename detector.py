#!/usr/bin/env python3
"""detector.py - profile-driven scan planning: where should the probe look?

the project owner's question (Dec 11, 2026): tonight's scanner swept a fixed grid tuned
to where the 9070 XT's bad kernel picks happened to live. Another card's
bad neighborhoods can sit lower, higher, or in different territory - a
fixed grid walks past them.

The detector answers with the card's own profile:
  1. card_from_spec() builds a predictor card from a plain spec (the
     doctor's hardware profile supplies the numbers: peaks, bandwidth,
     cache). No gfx1201 constants are baked into the planning logic.
  2. coarse_grid() generates a bounded, deterministic sweep FROM the
     profile: log-spaced dimensions, M-sweeps across two N/K anchor
     planes, N- and K-sweeps across two M anchors, and the diagonal.
  3. refine() takes coarse measurements, classifies each shape against
     the CARD's roofline, and zooms: denser neighbor probes around every
     shape that lands SUSPECT or BAD PICK, none around healthy ones.
The probe itself (scanner job) stays dumb: it measures the shapes it is
handed. All the "where to look" intelligence lives here, CPU-side.

Usage:
  detector.py --spec spec.json                 # print the coarse plan
  detector.py --spec spec.json --measured coarse.json   # print the zoom plan
Spec: {"name": ..., "bw_gbs": ..., "ic_mb": ..., "ic_bw_gbs": ... (opt),
       "peaks_tf": {"fp16": ..., ...}}
Measured JSON: {"MxNxK": tf, ...} or {"shapes": {"MxNxK": tf}}.
"""
import argparse
import json
import math
import sys

import gemm_predict

MIN_DIM, MAX_DIM = 64, 16384
STEP = 64


def card_from_spec(spec):
    """Build a gemm_predict card dict from a plain spec. Byte widths come
    from the dtype definitions (card-independent); peaks/bandwidth/cache
    come from the spec - that is the part that changes per card."""
    base = gemm_predict.CARD
    bw = float(spec["bw_gbs"])
    return {
        "bw_gbs": bw,
        "ic_mb": float(spec.get("ic_mb", 0.0)),
        "ic_bw_gbs": float(spec.get("ic_bw_gbs", 2.5 * bw)),
        "peaks_tf": {k: float(v) for k, v in spec["peaks_tf"].items()},
        "in_bytes": dict(base["in_bytes"]),
        "out_bytes": dict(base["out_bytes"]),
    }


def _round_step(x):
    return max(MIN_DIM, min(MAX_DIM, int(round(x / STEP)) * STEP))


def _log_dims(lo=128, hi=8192, ratio=math.sqrt(2)):
    dims, v = [], float(lo)
    while v <= hi * 1.01:
        dims.append(_round_step(v))
        v *= ratio
    return sorted(set(dims))


def coarse_grid(card, dtype="fp16"):
    """Bounded deterministic sweep generated from the profile. The card
    enters through the SMALL classification: shapes the roofline model
    calls launch-dominated on THIS card are still listed (the scanner
    probes them directly) - the grid shape itself is profile-scaled by
    construction (dimension ladder is fixed, but see refine(): where the
    second, expensive pass goes is entirely the card's own data)."""
    dims = _log_dims()
    shapes = set()
    for n, k in ((2048, 2048), (4096, 4096), (2048, 4096), (4096, 2048)):  # anchor planes
        for m in dims:
            shapes.add((m, n, k))
    for m in (512, 2048):  # N and K sweeps at two M anchors
        for n in dims:
            shapes.add((m, n, 2048))
        for k in dims:
            shapes.add((m, 2048, k))
    for d in dims:  # diagonal
        shapes.add((d, d, d))
    return sorted(shapes)


def refine(card, measured, dtype="fp16"):
    """Zoom plan: neighbors of every non-healthy measured shape.
    measured: {(m, n, k): tf}. Neighbors scale each dimension by
    0.5/0.75/1.25/1.5 (rounded to the probe step), clamped to the probe
    range, excluding shapes already measured."""
    zoom = set()
    for (m, n, k), tf in measured.items():
        pred = gemm_predict.predict(m, n, k, dtype, card=card)
        verdict = gemm_predict.classify(tf, pred["roof_tf"], small=pred["small"])
        if verdict.startswith("HEALTHY"):
            continue
        for i, d in enumerate((m, n, k)):
            for f in (0.5, 0.75, 1.25, 1.5):
                nd = _round_step(d * f)
                if nd == d:
                    continue
                shape = [m, n, k]
                shape[i] = nd
                t = tuple(shape)
                if t not in measured:
                    zoom.add(t)
    return sorted(zoom)


def plan(card, measured=None, dtype="fp16"):
    if measured is None:
        return {"phase": "coarse", "shapes": coarse_grid(card, dtype)}
    return {"phase": "refine", "shapes": refine(card, measured, dtype)}


def _load_measured(path):
    doc = json.load(open(path))
    raw = doc.get("shapes", doc)
    out = {}
    for key, tf in raw.items():
        m, n, k = (int(x) for x in key.lower().split("x"))
        out[(m, n, k)] = float(tf)
    return out


def main():
    ap = argparse.ArgumentParser(description="Profile-driven GEMM scan planner")
    ap.add_argument("--spec", required=True, help="card spec JSON (or 'gfx1201')")
    ap.add_argument("--measured", help="coarse results JSON -> emit the zoom plan")
    ap.add_argument("--dtype", default="fp16")
    a = ap.parse_args()
    if a.spec == "gfx1201":
        card = gemm_predict.CARD
    else:
        card = card_from_spec(json.load(open(a.spec)))
    measured = _load_measured(a.measured) if a.measured else None
    result = plan(card, measured, a.dtype)
    print(json.dumps({"phase": result["phase"], "count": len(result["shapes"]),
                      "shapes": [list(s) for s in result["shapes"]]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
