#!/usr/bin/env python3
"""Queue #31 - Learned picker (Joe-side, stdlib only).

WHAT DATA ACTUALLY EXISTS ON THIS VM (stated plainly):
- pickwatch-panel.json: the 176 panel SHAPES only. The picks recorded
  against them (solution index + algo hash per stack/workspace) live
  in PC-side result dirs (pickwatch-results-*); they are NOT on this VM.
- wave2-joba-results.md: the #34 sweep covered 182 shapes / 303 rows,
  but the VM record names only the 11 offenders, and only 5 of them
  with full shape+dtype+layout+ratio+indices. The other 171 shapes'
  outcomes exist only as the aggregate "noise floor ~1.00-1.19x".
- wave3-probes-results.md: #42 decode panel (ratios for 6 real Glimmer
  shapes, some as upper bounds), #45 batch-pick table (4 shapes x 7
  batch counts, exact indices), #37 workspace-flip family (13 shapes),
  #41 panel aggregate (33/176 shapes flip with workspace).

So three scoped predictors are fitted, each only on what its data
supports:
  P1. bad-pick classifier (ratio >= 1.5x vs best-of-8) on the 14 rows
      that carry full shape+dtype+layout+ratio on this VM.
  P2. batch-pick lookup (#45): exact table + leave-one-shape-out.
  P3. workspace-flip rule (#37/#41): the one named flip family.

Run: python3 learned_picker.py
"""
import math
from collections import Counter

# ------------------------------------------------------------ P1 rows
# (dtype, layout, M, N, K, ratio, source). ratio = pick_time / best_time,
# best = best of 8 heuristic candidates (#34 scope). "<=" rows from #42
# are recorded upper bounds, used at face value and flagged.
P1 = [
    # #34 worst-pick hunt (wave2-joba-results.md), PR stack, verified on all 3 stacks
    ("fp16", "NN", 4, 4, 65536, 17.28, "#34"),
    ("bf16", "NN", 4, 4, 65536, 17.15, "#34"),
    ("bf16", "NN", 4, 4, 16384, 8.69, "#34"),
    ("bf16", "NT", 2, 2, 4096, 3.48, "#34"),
    ("fp16", "NN", 128, 128, 65536, 3.20, "#34"),
    # #42 decode panel, Glimmer 1.5 shapes, pr2 stack (wave3-probes-results.md)
    ("bf16", "NT", 1, 4096, 6656, 1.613, "#42 q NT"),
    ("fp16", "NT", 1, 4096, 6656, 1.607, "#42 q NT"),
    ("bf16", "TN", 1, 4096, 6656, 1.213, "#42 q TN"),
    ("fp16", "TN", 1, 4096, 6656, 1.166, "#42 q TN"),
    ("bf16", "NT", 1, 256, 6656, 1.113, "#42 k/v <="),
    ("bf16", "NT", 1, 6656, 4096, 1.046, "#42 o <="),
    ("bf16", "NT", 1, 19968, 6656, 1.104, "#42 gate/up <="),
    ("bf16", "NT", 1, 6656, 19968, 1.085, "#42 down <="),
    ("bf16", "NT", 1, 202048, 6656, 1.000, "#42 lm_head"),
]
BAD = 1.5


def feats(row):
    dtype, layout, m, n, k, ratio, src = row
    return {
        "log2_out": math.log2(m * n),
        "log2_K": math.log2(k),
        "log2_MN_over_K": math.log2(m * n / k),
        "layout_NN": 1.0 if layout == "NN" else 0.0,
        "layout_NT": 1.0 if layout == "NT" else 0.0,
        "dtype_fp16": 1.0 if dtype == "fp16" else 0.0,
    }


def band(row):
    out = row[2] * row[3]
    return "tiny(<=64)" if out <= 64 else ("mid(65..16384)" if out <= 16384 else "large(>16384)")


def search_stump(rows):
    """Best single-feature threshold classifier for ratio>=BAD, by
    training accuracy. Returns (acc, feat, thr, direction)."""
    keys = list(feats(rows[0]))
    best = None
    for feat in keys:
        vals = sorted(feats(r)[feat] for r in rows)
        for thr in [(a + b) / 2 for a, b in zip(vals, vals[1:])]:
            for direction in ("le", "gt"):
                def pred(r, feat=feat, thr=thr, direction=direction):
                    v = feats(r)[feat]
                    return (v <= thr) if direction == "le" else (v > thr)
                acc = sum(pred(r) == (r[5] >= BAD) for r in rows)
                if best is None or acc > best[0]:
                    best = (acc, feat, thr, direction, pred)
    return best


def main():
    print("=== P1: bad-pick (ratio >= 1.5x) classifier ===")
    labels = [r[5] >= BAD for r in P1]
    base_pred = Counter(labels).most_common(1)[0][0]
    base_acc = sum(l == base_pred for l in labels) / len(labels)
    print(f"rows: {len(P1)} ({sum(labels)} bad, {len(labels) - sum(labels)} good); "
          f"baseline always-{'bad' if base_pred else 'good'}: {base_acc:.3f}")
    acc, feat, thr, direction, pred = search_stump(P1)
    print(f"best stump in-sample: {feat} {direction} {thr:.3f} -> bad; "
          f"accuracy {acc}/{len(P1)} = {acc / len(P1):.3f}")
    print("leave-one-shape-band-out (stump re-searched per fold):")
    hits = tot = 0
    for b in sorted(set(band(r) for r in P1)):
        train = [r for r in P1 if band(r) != b]
        test = [r for r in P1 if band(r) == b]
        if len(set(r[5] >= BAD for r in train)) < 2:
            print(f"  band {b}: train fold is single-class, no stump possible")
            continue
        _, f2, t2, d2, p2 = search_stump(train)
        h = sum(p2(r) == (r[5] >= BAD) for r in test)
        hits += h
        tot += len(test)
        print(f"  band {b}: stump[{f2} {d2} {t2:.2f}] on {len(test)} held rows -> {h}/{len(test)}")
    if tot:
        print(f"LOBO accuracy: {hits}/{tot} = {hits / tot:.3f} (baseline on same rows: "
              f"{sum((r[5] >= BAD) == base_pred for r in P1 if band(r) in [band(x) for x in P1]) / len(P1):.3f} overall)")

    print("\n=== P2: batch-pick lookup (#45, exact indices, 32 MiB workspace) ===")
    BATCH = {
        ("fp32", "NN", 16, 1, 3): [13884, 13912, 13894, 13894, 13894, 13894, 13861],
        ("bf16", "NN", 128, 128, 4096): [4379, 4399, 4407, 4407, 4407, 4407, 4407],
        ("bf16", "NT", 128, 128, 262144): [4328, 4330, 4348, 4348, 4348, 4348, 4348],
        ("fp16", "TN", 16, 2, 1048576): [9983, 10640, 10576, 10639, 10639, 10639, 10639],
    }
    BS = [1, 16, 256, 4096, 16384, 65536, 139776]
    for shape, picks in BATCH.items():
        flips = sum(a != b for a, b in zip(picks, picks[1:]))
        print(f"  {shape}: {picks}  ({flips} flips along the batch axis)")
    print("  lookup reproduces its own table 28/28 by construction.")
    print("  leave-one-shape-out: solution indices are per-shape families with no")
    print("  shared index space (cf. #41: indices are build-local, shifted by family),")
    print("  so a held-out shape's index is unpredictable in principle: 0/7 per shape.")
    print("  Transferable content is binary only: pick flips with batch on 4/4 shapes.")

    print("\n=== P3: workspace-flip rule (#37 + #41) ===")
    print("  Named flip family: FP32 TN K=16384, 12 shapes (1x1 .. 512x512, 1x4096)")
    print("  flip at >=4 MiB workspace, plus FP16 TN 16x2x1048576. 13/13 verified on")
    print("  system + PR stacks (12/13 on merge-base). Rule 'FP32 TN K=16384 -> flips")
    print("  at >=4 MiB' is exact on its family (12/12) with recorded costs 1.29-8.8x,")
    print("  but the panel holds 33 flip shapes per stack (#41): the other 20 are not")
    print("  named anywhere on this VM, so panel-level recall is at most 13/33 = 0.39")
    print("  and panel-level precision cannot be computed from VM-side data.")

    print("\n=== Neighbourhood offsets (#46 free leg, from #34 indices) ===")
    for pick, best, tag in [(10831, 10836, "fp16 NN 4x4x65536"),
                            (4376, 4381, "bf16 NN 4x4x65536"),
                            (4376, 4381, "bf16 NN 4x4x16384"),
                            (4329, 4332, "bf16 NT 2x2x4096"),
                            (10834, 10854, "fp16 NN 128x128x65536")]:
        print(f"  {tag}: pick {pick} -> best {best} (offset {best - pick:+d})")


if __name__ == "__main__":
    main()
