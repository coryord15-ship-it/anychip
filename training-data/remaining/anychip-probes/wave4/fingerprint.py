#!/usr/bin/env python3
"""Queue #11 - Distribution fingerprint (Joe-side).

Computes cheap distribution stats for every data class whose SAMPLE
is on this VM (the asset-grade samples, regenerated exactly as
asset-grade/asset_grade.py generated them) and pairs them with the
winner recorded in the grades. The one class whose sample is NOT on
this VM - the real Qwen4 weight tensor (GGUF lives on Cory's PC) -
enters with only the stats RESULTS-B.md recorded (mean/std/range);
its kurtosis / outlier / entropy stats were never recorded anywhere.

Predictor: exhaustive search over single-feature threshold rules
(feature, threshold, direction), scored by leave-one-class-out (LOCO).
Baseline: always predict the global winner.

Run: python3 fingerprint.py
"""
import math
import numpy as np
from PIL import Image

WS = "~/workspace"


def stats(x):
    x = np.asarray(x, dtype=np.float64).ravel()
    mu, sd = float(x.mean()), float(x.std())
    z = (x - mu) / sd if sd > 0 else np.zeros_like(x)
    hist, _ = np.histogram(x, bins=256)
    p = hist[hist > 0] / hist.sum()
    med_abs = float(np.median(np.abs(x))) or 1e-12
    return {
        "mean": mu, "std": sd, "min": float(x.min()), "max": float(x.max()),
        "range_over_std": float((x.max() - x.min()) / sd) if sd > 0 else 0.0,
        "kurtosis_excess": float(np.mean(z ** 4) - 3.0),
        "outlier_frac_3sigma": float(np.mean(np.abs(z) > 3)),
        "near_zero_frac": float(np.mean(np.abs(x) < 0.02 * np.max(np.abs(x)))),
        "entropy_bits": float(-np.sum(p * np.log2(p))),
        "maxabs_over_medianabs": float(np.max(np.abs(x)) / med_abs),
        "signed": bool(x.min() < 0),
        "bounded_01": bool(x.min() >= 0 and x.max() <= 1.0),
    }


def center_crop(im, size):
    w, h = im.size
    x0, y0 = (w - size) // 2, (h - size) // 2
    return im.crop((x0, y0, x0 + size, y0 + size))


def normals_from_height(h, strength):
    gx = np.gradient(h, axis=1)
    gy = np.gradient(h, axis=0)
    n = np.stack([-gx * strength, gy * strength, np.ones_like(h)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return np.stack([n[..., 0] * 0.5 + 0.5, n[..., 1] * 0.5 + 0.5], axis=-1)


def load_classes():
    classes = {}
    hair = Image.open(f"{WS}/syophyte-0-3/elf-finish/hair-albedo.png").convert("RGB")
    classes["albedo_hair"] = np.asarray(center_crop(hair, 512), dtype=np.float64) / 255.0
    dock = Image.open(f"{WS}/syophyte-0-3/city-reference-20261225/05-the-dock.jpg").convert("RGB")
    classes["albedo_dock"] = np.asarray(center_crop(dock, 512), dtype=np.float64) / 255.0

    with open(f"{WS}/syophyte-0-3/terrain-proto/proof-heightfield.pgm", "rb") as fh:
        fh.readline()
        dims = fh.readline()
        while dims.startswith(b"#"):
            dims = fh.readline()
        fh.readline()
        w, hgt = (int(v) for v in dims.split())
        raw = np.frombuffer(fh.read(), dtype=np.uint8).reshape(hgt, w)
    classes["normal_terrain"] = normals_from_height(raw.astype(np.float64) / 255.0, 2.0)

    rng = np.random.default_rng(20261227)
    size = 512
    noise = np.zeros((size, size))
    amp, freq = 1.0, 4
    for _ in range(5):
        g = rng.random((freq, freq))
        layer = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize(
            (size, size), Image.BICUBIC), dtype=np.float64) / 255.0
        noise += amp * layer
        amp *= 0.5
        freq *= 2
    noise /= noise.max()
    classes["normal_relief"] = normals_from_height(noise, 3.0)
    classes["normal_steep"] = normals_from_height(noise, 14.0)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
    lm = np.full((size, size), 0.08)
    for (cx, cy, peak, sig) in [(120, 130, 2.3, 55), (390, 110, 1.7, 40),
                                (260, 330, 2.0, 70), (90, 420, 1.2, 30),
                                (430, 400, 1.5, 48)]:
        lm += peak * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig ** 2)))
    band = 1.0 / (1.0 + np.exp(-(xx - 300.0) / 18.0))
    lm *= 0.35 + 0.65 * band
    lm *= 0.85 + 0.3 * (xx / size)
    classes["lightmap_narrow"] = lm
    return classes


# Winners at each class's own recorded ruler, bf16 reference excluded.
# Source: RESULTS-asset-grade.md / results-asset-grade.json (int8 wins all
# six asset classes); RESULTS-B.md / winners.json (fp8_e4m3 on real weights).
WINNERS = {
    "albedo_hair": "int8", "albedo_dock": "int8", "normal_terrain": "int8",
    "normal_relief": "int8", "normal_steep": "int8", "lightmap_narrow": "int8",
    "weights_real_qwen4": "fp8_e4m3",
}
# Recorded-only stats for the weight tensor (RESULTS-B.md): mean -0.00002,
# std 0.0272, range [-0.511, 0.610], n = 4,199,936. Nothing else recorded.
WEIGHTS_RECORDED = {"mean": -0.00002, "std": 0.0272, "min": -0.511, "max": 0.610,
                    "range_over_std": (0.610 - (-0.511)) / 0.0272,
                    "signed": True, "bounded_01": False}


def main():
    classes = load_classes()
    feats = {name: stats(arr) for name, arr in classes.items()}
    feats["weights_real_qwen4"] = WEIGHTS_RECORDED
    names = list(WINNERS)
    labels = [WINNERS[n] for n in names]

    print("=== Fingerprints (recomputed from samples on this VM; weights = recorded stats only) ===")
    keys = ["std", "range_over_std", "kurtosis_excess", "outlier_frac_3sigma",
            "near_zero_frac", "entropy_bits", "maxabs_over_medianabs", "signed"]
    for n in names:
        f = feats[n]
        row = "  ".join(f"{k}={f[k]:.4g}" if isinstance(f.get(k), float) else f"{k}={f.get(k, 'NOT RECORDED')}" for k in keys)
        print(f"{n:>20} winner={WINNERS[n]:<9} {row}")

    from collections import Counter
    global_winner, gw_count = Counter(labels).most_common(1)[0]
    print(f"\nBaseline (always predict global winner '{global_winner}'): "
          f"{gw_count}/{len(names)} = {gw_count / len(names):.3f}")

    # Exhaustive single-feature threshold rules. Only features present
    # for EVERY class are eligible. HONEST evaluation = nested LOCO:
    # for each held-out class the rule search is re-run on the remaining
    # classes only, then the held-out class is predicted. (Scoring a
    # rule that was selected on all classes against those same classes
    # is selection leakage and is reported only to be disowned.)
    common = [k for k in keys if all(k in feats[n] for n in names)]
    print(f"Features available for every class: {common}")

    def search(train_names):
        best = None
        for feat in common:
            vals = sorted(feats[n][feat] for n in train_names
                          if isinstance(feats[n][feat], (int, float)))
            if len(set(vals)) < 2:
                continue
            for thr in [(a + b) / 2 for a, b in zip(vals, vals[1:])]:
                for direction in ("le", "gt"):
                    for lab_lo, lab_hi in (("int8", "fp8_e4m3"), ("fp8_e4m3", "int8")):
                        def predict(f, feat=feat, thr=thr, direction=direction,
                                    lab_lo=lab_lo, lab_hi=lab_hi):
                            v = f[feat]
                            return lab_lo if (v <= thr if direction == "le" else v > thr) else lab_hi
                        acc = sum(predict(feats[n]) == WINNERS[n] for n in train_names)
                        if best is None or acc > best[0]:
                            best = (acc, feat, thr, direction, lab_lo, lab_hi, predict)
        return best

    full = search(names)
    print(f"\nBest rule selected on ALL classes (in-sample {full[0]}/{len(names)}): "
          f"if {full[1]} {full[3]} {full[2]:.4g} -> {full[4]} else {full[5]}")
    print("  NOTE: its apparent 7/7 is selection leakage - the threshold sits in the")
    print(f"  gap between normal_terrain (36.26) and weights (41.21) on range_over_std,")
    print("  two single points. Not a validated result.")

    print("\nNested leave-one-class-out (rule re-searched without the held-out class):")
    hits = 0
    for held in names:
        b = search([n for n in names if n != held])
        pred = b[6](feats[held]) if b else global_winner
        ok = pred == WINNERS[held]
        hits += ok
        print(f"  hold out {held:>20}: rule[{b[1]} {b[3]} {b[2]:.4g}] -> {pred:<9} "
              f"true={WINNERS[held]:<9} {'OK' if ok else 'MISS'}")
    print(f"\nNested LOCO accuracy: {hits}/{len(names)} = {hits / len(names):.3f}")
    print(f"Baseline (always '{global_winner}'): {gw_count}/{len(names)} = {gw_count / len(names):.3f}")
    print(f"Fingerprint predictor adds {hits - gw_count:+d} held-out classes over baseline.")


if __name__ == "__main__":
    main()
