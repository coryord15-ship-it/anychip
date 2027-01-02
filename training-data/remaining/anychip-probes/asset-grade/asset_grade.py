#!/usr/bin/env python3
"""asset_grade.py - re-grade AnyChip's leading formats on GAME ASSET data.

Joe-side only (this VM). Imports the AnyChip repo's format_simulator
READ-ONLY (sys.path, no repo edits) so the quantization semantics are
exactly the ones the weight campaign used:
  - float layouts via format_simulator._quantize_array (the module's own
    vectorized twin of quantize_one, held to exact agreement in the
    repo's tests)
  - int / block specs via format_simulator.quantize_spec

Asset set (provenance is stated per sample and in the results):
  ALBEDO  (real)  hair-albedo.png center crop 512x512 - SYOPHYTE elf
                  character work product (elf-finish/)
  ALBEDO  (real)  city-reference 05-the-dock.jpg center crop 512x512 -
                  the photo Cory's texture-sniping ruling draws from
  NORMAL  (real-derived) terrain-proto/proof-heightfield.pgm 257x257,
                  tangent-space normals via Sobel, +Y up, RG stored,
                  B reconstructed (SYOPHYTE material standard)
  NORMAL  (synthetic) fBm relief heightfield 512x512 -> same normal
                  derivation; labelled synthetic, steeper detail than
                  the gentle terrain proof
  LIGHTMAP (synthetic) baked-light field 512x512: ambient floor +
                  gaussian lamp pools + soft shadow band, HDR 0..~2.4.
                  SYOPHYTE ships no lightmap texture file (its baked
                  data is shade/AO suggestions, no file on this VM), so
                  this kind is representative-synthetic BY NECESSITY
                  and is labelled as such everywhere.

Formats (the weight campaign's ladder):
  fp8_e4m3 bare            8.00 bits/value   (weight champion)
  fp4_e2m1 block32 fp32-scale  5.00 bits/value (best blocked fp4 on weights)
  fp4_e2m1 block32 e8m0-scale  4.25 bits/value (mxfp4 as registered)
  int8 per-plane unsigned  8.00 bits/value   (the texture incumbent shape)
  bf16                     16.00 bits/value  (reference only)

Domains: albedo graded on the STORED sRGB values in [0,1] (the shipping
decision); normals on stored RG in [0,1] with B reconstructed and the
vector renormalized before the angle is taken; lightmap on linear HDR
values directly.

Rulers: albedo -> per-channel RMS (in 8-bit units), PSNR, CIE76 dE in
Lab (mean + p95). Normals -> angular error in degrees (mean/p95/p99/
max, % of texels over 1 and 2 degrees). Lightmap -> relative RMS,
mean abs % error above a 1% floor, PSNR after Reinhard tonemap.
"""
import json
import math
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, "~/workspace/repo-fix/anychip")
import format_simulator as fs  # noqa: E402

WS = "~/workspace"
OUT = {}

# ---------------------------------------------------------------- specs
FP8 = fs.candidate_from_registry("fp8_e4m3")
BF16 = fs.candidate_from_registry("bf16")
FP4_EL = fs.candidate_from_registry("fp4_e2m1")
SPEC_FP4_FP32 = {"kind": "block", "name": "fp4_e2m1/b32/fp32scale",
                 "element": FP4_EL, "block_size": 32, "scale": "fp32"}
SPEC_FP4_E8M0 = {"kind": "block", "name": "fp4_e2m1/b32/e8m0scale",
                 "element": FP4_EL, "block_size": 32, "scale": "e8m0"}
SPEC_INT8 = {"kind": "int", "name": "int8/plane", "bits": 8, "signed": False}

FLOAT_SPECS = [("fp8_e4m3", FP8), ("bf16", BF16)]
BLOCK_SPECS = [("fp4_e2m1/b32/fp32scale", SPEC_FP4_FP32),
               ("fp4_e2m1/b32/e8m0scale", SPEC_FP4_E8M0)]


def q_plane(plane, name, spec):
    """Quantize one 2D plane (float64, finite) with a float layout dict."""
    return fs._quantize_array(plane.ravel(), spec).reshape(plane.shape)


def q_spec(plane, spec):
    return np.asarray(fs.quantize_spec(list(plane.ravel()), spec),
                      dtype=np.float64).reshape(plane.shape)


def q_int8_plane(plane):
    return q_spec(plane, SPEC_INT8)


def bpv_of(name, spec, n):
    if name == "int8/plane":
        return fs.spec_bits_per_value(spec, n)
    if isinstance(spec, dict) and spec.get("kind") == "block":
        return fs.spec_bits_per_value(spec, n)
    return float(fs.bits_per_element(spec))


def all_formats():
    """(label, quantize-fn(plane)->plane, bits/value or None)"""
    out = []
    for name, spec in FLOAT_SPECS:
        out.append((name, (lambda s: lambda p: q_plane(p, s["name"], s))(spec),
                    float(fs.bits_per_element(spec))))
    for name, spec in BLOCK_SPECS:
        out.append((name, (lambda s: lambda p: q_spec(p, s))(spec),
                    fs.spec_bits_per_value(spec, 512 * 512)))
    out.append(("int8/plane", q_int8_plane,
                fs.spec_bits_per_value(SPEC_INT8, 512 * 512)))
    return out


FORMATS = all_formats()

# ---------------------------------------------------------------- rulers
def srgb_to_lab(rgb):
    """rgb in [0,1] sRGB -> CIE Lab (D65)."""
    lin = np.where(rgb <= 0.04045, rgb / 12.92,
                   ((rgb + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]])
    xyz = lin @ m.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def grade_albedo(img, label):
    """img: HxWx3 float64 in [0,1] (stored sRGB values)."""
    rows = {}
    lab0 = srgb_to_lab(img)
    for name, qf, bpv in FORMATS:
        dec = np.stack([qf(img[..., c]) for c in range(3)], axis=-1)
        err255 = (dec - img) * 255.0
        rms = float(np.sqrt(np.mean(err255 ** 2)))
        psnr = float(20.0 * math.log10(255.0 / rms)) if rms > 0 else float("inf")
        de = np.sqrt(np.sum((srgb_to_lab(dec) - lab0) ** 2, axis=-1))
        rows[name] = {
            "bits_per_texel": round(3 * bpv, 3),
            "rms_8bit_units": round(rms, 4),
            "psnr_db": round(psnr, 2) if math.isfinite(psnr) else "inf",
            "dE_mean": round(float(np.mean(de)), 4),
            "dE_p95": round(float(np.percentile(de, 95)), 4),
            "max_abs_err_8bit": round(float(np.max(np.abs(err255))), 3),
        }
    return {"sample": label, "ranking_by": "dE_mean (then PSNR)",
            "formats": rows}


def decode_normals(rg):
    """rg: HxWx2 stored [0,1] -> unit normals with B reconstructed."""
    xy = rg * 2.0 - 1.0
    z = np.sqrt(np.clip(1.0 - np.sum(xy ** 2, axis=-1), 0.0, None))
    n = np.stack([xy[..., 0], xy[..., 1], z], axis=-1)
    return n / np.linalg.norm(n, axis=-1, keepdims=True)


def grade_normals(rg, label):
    n0 = decode_normals(rg)
    tilt = np.degrees(np.arccos(np.clip(n0[..., 2], -1, 1)))
    rows = {}
    for name, qf, bpv in FORMATS:
        dec = np.stack([qf(rg[..., c]) for c in range(2)], axis=-1)
        n1 = decode_normals(dec)
        ang = np.degrees(np.arccos(
            np.clip(np.sum(n0 * n1, axis=-1), -1.0, 1.0)))
        rows[name] = {
            "bits_per_texel": round(2 * bpv, 3),
            "ang_mean_deg": round(float(np.mean(ang)), 4),
            "ang_p95_deg": round(float(np.percentile(ang, 95)), 4),
            "ang_p99_deg": round(float(np.percentile(ang, 99)), 4),
            "ang_max_deg": round(float(np.max(ang)), 3),
            "pct_over_1deg": round(float(100.0 * np.mean(ang > 1.0)), 3),
            "pct_over_2deg": round(float(100.0 * np.mean(ang > 2.0)), 3),
        }
    return {"sample": label,
            "original_mean_tilt_deg": round(float(np.mean(tilt)), 3),
            "ranking_by": "ang_mean_deg", "formats": rows}


def grade_lightmap(lm, label):
    rms0 = float(np.sqrt(np.mean(lm ** 2)))
    tm0 = lm / (1.0 + lm)
    rows = {}
    for name, qf, bpv in FORMATS:
        dec = qf(lm)
        err = dec - lm
        rel_rms = float(np.sqrt(np.mean(err ** 2)) / rms0)
        mask = lm > 0.01 * float(lm.max())
        mape = float(np.mean(np.abs(err[mask]) / lm[mask])) * 100.0
        tm1 = dec / (1.0 + dec)
        rms_tm = float(np.sqrt(np.mean((tm1 - tm0) ** 2)))
        psnr = float(20.0 * math.log10(1.0 / rms_tm)) if rms_tm > 0 else float("inf")
        rows[name] = {
            "bits_per_texel": round(bpv, 3),
            "rel_rms": round(rel_rms, 5),
            "mean_abs_pct_err_above_floor": round(mape, 3),
            "tonemapped_psnr_db": round(psnr, 2) if math.isfinite(psnr) else "inf",
        }
    return {"sample": label, "ranking_by": "rel_rms", "formats": rows}


# ---------------------------------------------------------------- assets
def center_crop(im, size):
    w, h = im.size
    x0, y0 = (w - size) // 2, (h - size) // 2
    return im.crop((x0, y0, x0 + size, y0 + size))


hair = Image.open(f"{WS}/syophyte-0-3/elf-finish/hair-albedo.png").convert("RGB")
hair = np.asarray(center_crop(hair, 512), dtype=np.float64) / 255.0
OUT["albedo_hair_REAL"] = grade_albedo(
    hair, "hair-albedo.png center 512x512 (REAL, SYOPHYTE elf work)")

dock = Image.open(f"{WS}/syophyte-0-3/city-reference-20261225/05-the-dock.jpg").convert("RGB")
dock = np.asarray(center_crop(dock, 512), dtype=np.float64) / 255.0
OUT["albedo_dockphoto_REAL"] = grade_albedo(
    dock, "05-the-dock.jpg center 512x512 (REAL photo, texture source)")


def normals_from_height(h, strength):
    gx = np.gradient(h, axis=1)
    gy = np.gradient(h, axis=0)
    n = np.stack([-gx * strength, gy * strength,
                  np.ones_like(h)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    rg = np.stack([n[..., 0] * 0.5 + 0.5, n[..., 1] * 0.5 + 0.5], axis=-1)
    return rg


with open(f"{WS}/syophyte-0-3/terrain-proto/proof-heightfield.pgm", "rb") as fh:
    magic = fh.readline()
    dims = fh.readline()
    while dims.startswith(b"#"):
        dims = fh.readline()
    maxv = fh.readline()
    w, hgt = (int(v) for v in dims.split())
    raw = np.frombuffer(fh.read(), dtype=np.uint8).reshape(hgt, w)
terrain_h = raw.astype(np.float64) / 255.0
rg_terrain = normals_from_height(terrain_h, strength=2.0)
OUT["normal_terrain_REALDERIVED"] = grade_normals(
    rg_terrain, "proof-heightfield.pgm 257x257 -> normals (REAL data, derived)")

rng = np.random.default_rng(20261227)
size = 512
noise = np.zeros((size, size))
amp, freq = 1.0, 4
for _ in range(5):
    g = rng.random((freq, freq))
    layer = np.asarray(Image.fromarray(
        (g * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC),
        dtype=np.float64) / 255.0
    noise += amp * layer
    amp *= 0.5
    freq *= 2
noise /= noise.max()
rg_relief = normals_from_height(noise, strength=3.0)
OUT["normal_relief_SYNTHETIC"] = grade_normals(
    rg_relief, "fBm relief 512x512 -> normals (SYNTHETIC, steeper detail)")

yy, xx = np.mgrid[0:size, 0:size].astype(np.float64)
lm = np.full((size, size), 0.08)
for (cx, cy, peak, sig) in [(120, 130, 2.3, 55), (390, 110, 1.7, 40),
                            (260, 330, 2.0, 70), (90, 420, 1.2, 30),
                            (430, 400, 1.5, 48)]:
    lm += peak * np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig ** 2)))
band = 1.0 / (1.0 + np.exp(-(xx - 300.0) / 18.0))
lm *= 0.35 + 0.65 * band
lm *= 0.85 + 0.3 * (xx / size)
OUT["lightmap_SYNTHETIC"] = grade_lightmap(
    lm, "baked-light field 512x512, HDR 0.08..~2.4 (SYNTHETIC representative)")

print(json.dumps(OUT, indent=2))
with open(f"{WS}/anychip-probes/asset-grade/results-asset-grade.json", "w") as fh:
    json.dump(OUT, fh, indent=2)
