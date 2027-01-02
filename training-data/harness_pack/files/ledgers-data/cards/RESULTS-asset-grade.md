# Asset-format grading — the weight ladder re-graded on game assets

**Simulation-grade, Joe-side (this VM), Dec 27, 2026.** Repo untouched;
quantization semantics are the AnyChip repo's own `format_simulator`
(imported read-only — float layouts via its vectorized quantizer, int
and block specs via `quantize_spec`), i.e. the exact semantics the
weight campaign graded with. Script:
`asset-grade/asset_grade.py`; full numbers:
`asset-grade/results-asset-grade.json`.

**The weight ranking being tested** (real pooled weights,
RESULTS-blockscale-fp4.md): fp8_e4m3 rel RMS **0.0514** > blocked
fp4_e2m1/b32 fp32-scale **0.1007** (~2× fp8) > blocked fp4 e8m0-scale
**0.1263**. int8 was never the weight pick — `fp8_pick_e4m3` is the
crowned rule in winners.json.

**Asset set — provenance stated per sample, nothing synthetic passed
off as real:**

| Kind | Sample | Provenance |
|---|---|---|
| Albedo | `elf-finish/hair-albedo.png`, centre 512×512 | **REAL** — SYOPHYTE elf character work product |
| Albedo | city-reference `05-the-dock.jpg`, centre 512×512 | **REAL** photo — the texture-sniping source set |
| Normal | `terrain-proto/proof-heightfield.pgm` 257×257 → Sobel normals, RG stored, B reconstructed | **REAL data, derived** |
| Normal | fBm relief 512×512 → normals, two strengths (mean tilt 0.9° and 4.2°) | **SYNTHETIC** representative |
| Lightmap | baked-light field 512×512, HDR 0.08–~2.4 (ambient floor + lamp pools + soft shadow band) | **SYNTHETIC** — by necessity: SYOPHYTE ships no lightmap texture file (its baked data is shade/AO, no file exists on this VM), so this kind is representative-only |

Domains: albedo graded on the stored sRGB values in [0,1] (the
shipping decision); normals on stored RG with B reconstructed and the
vector renormalized before the angle is taken; lightmap on linear HDR
values. Rulers: albedo → RMS (8-bit units), PSNR, CIE76 ΔE (mean/p95;
~2.3 is the just-noticeable line); normals → angular error in degrees;
lightmap → relative RMS + PSNR after Reinhard tonemap.

## Albedo — ranking FLIPS, and blocked fp4 is disqualified

ΔE mean (hair / dock photo), at bits per texel:

| Format | bits/texel | ΔE mean | ΔE p95 | PSNR dB |
|---|---|---|---|---|
| int8 per-plane | 24 | **0.30 / 0.27** | 0.46 / 0.51 | 58.7 / 60.8 |
| bf16 (reference) | 48 | 0.10 / 0.11 | 0.24 / 0.27 | 59.7 / 60.9 |
| fp8_e4m3 | 24 | 3.93 / 2.89 | 7.52 / 6.44 | 35.1 / 37.5 |
| fp4 blk32 fp32-scale | 15 | 9.68 / 7.18 | 26.6 / 20.9 | 21.8 / 26.3 |
| fp4 blk32 e8m0-scale | 12.75 | 11.20 / 10.94 | 32.4 / 24.1 | 22.3 / 25.1 |

At equal bits (24/texel), plain int8 beats fp8_e4m3 by **~13×** on
ΔE. fp8's ΔE p95 of 6.4–7.5 is visible banding/wrong-colour territory.
Blocked fp4 — the weight ladder's runner-up at "only ~2× fp8's
error" — is **~3× fp8 and ~30× int8** here, with ΔE p95 up to 32:
not a texture format at any plausible tolerance. The "half of fp8's
bits" pitch dies on albedo: the error is not proportional. (Within
fp4, the weights' fp32-scale < e8m0-scale ordering does not hold
cleanly either — RMS flips between the two samples.)

Why: texture values are bounded [0,1] data that want a uniform
absolute grid; fp8's grid is relative (12.5% steps), so near 1.0 its
step is 8 code values of the 8-bit source. int8 *is* the source's own
grid, with a per-plane scale on top.

## Normal maps — ranking FLIPS; the <1°-at-4-bits hope is refuted

Mean angular error in degrees (max in brackets), at bits per texel:

| Format | bits/texel | Terrain (real-derived) | Relief (synth) | Steep relief (synth) |
|---|---|---|---|---|
| int8 per-plane | 16 | **0.125° [0.20°]** | **0.090° [0.17°]** | **0.106° [0.20°]** |
| bf16 (reference) | 32 | 0.064° [0.32°] | 0.133° [0.31°] | 0.134° [0.32°] |
| fp8_e4m3 | 16 | 0.766° [4.92°] | 0.899° [2.96°] | 2.113° [5.06°] |
| fp4 blk32 e8m0 | 8.5 | 1.039° [15.7°] | 0.903° [3.27°] | 4.149° [13.6°] |
| fp4 blk32 fp32 | 10 | 1.178° [17.2°] | 1.184° [4.09°] | 5.424° [15.3°] |

int8 holds every sample to a **0.20° maximum** — 0% of texels over
1°. fp8_e4m3 at the *same* 16 bits/texel puts 34–86% of texels over
1°. Blocked fp4's means (0.9–5.4°) hide the real problem in its
tails: p99 up to 11.4°, max 17.2° — on the steep sample its error is
the size of the signal (mean tilt 4.2°). The daily note's test
question — *a format that holds normals to <1° at ~4 bits/texel
halves an asset class* — is answered **no**: nothing in this ladder
does it; the 4-bit formats don't hold normals at all.

Why: stored RG values cluster near 0.5, where fp8_e4m3's absolute
step is coarse and int8's uniform step is fine. Same T1 lesson, new
data class: the ranking is a property of the distribution.

## Lightmap — order MATCHES among the floats, crown still flips

Relative RMS (synthetic sample — read with that label on):

| Format | bits/texel | rel RMS | tonemapped PSNR |
|---|---|---|---|
| bf16 (reference) | 16 | 0.0017 | 70.9 dB |
| int8 per-plane | 8 | **0.0039** | 57.0 dB |
| fp8_e4m3 | 8 | 0.0262 | 46.8 dB |
| fp4 blk32 fp32-scale | 5 | 0.0938 | 34.9 dB |
| fp4 blk32 e8m0-scale | 4.25 | 0.1082 | 34.7 dB |

fp8 > blocked fp4, fp32-scale < e8m0-scale: the weight ordering
among the float formats **transfers here**, at roughly weight-like
spacing. But at equal 8 bits int8 beats fp8 by **6.7×**, because
this data's dynamic range is narrow (~30×) and smooth — fp8's
dynamic-range advantage, the whole reason it won on weights, has
nothing to bite on. Caveat: a bake with true sun-hot range
(100×+) is exactly the case that could re-crown fp8; unmeasured.

## Verdict for SYOPHYTE

**The weight ranking does not transfer to assets.** Two full flips
(albedo, normals) and one partial (lightmap). Per-kind picks from
this grade:

- **Albedo: ship plain 8-bit per channel** (the incumbent). int8
  wins outright; fp8 at the same size is visibly wrong; blocked fp4
  is disqualified.
- **Normals: ship RG8** — which is already SYOPHYTE's material
  standard. int8's 0.20° worst case is the best measured result in
  this whole grade; no packed format is within reach of it.
- **Baked light/shade: int8 at 8 bits** for narrow-range bakes;
  fp8_e4m3 stays a live option *only* if a future bake's range is
  genuinely wide — decide from the bake's measured range, not from
  the weight crown.
- **Blocked fp4: no asset kind.** Its one honest use remains
  weights, where the campaign already crowned it runner-up.
- The weight pipeline is untouched by all of this — formats are
  per-data-class picks, which is T1's lesson arriving a third time.

**What nobody checked:** the rendered-frame visual verdict (Cory's
eyes — these are metric grades); a wide-range (sun-hot) lightmap;
ORM maps (no file exists yet to grade); mip interaction
(quantize-then-mip vs mip-then-quantize); 2D-tile blocking for fp4
(blocks here run over raster-flattened planes as in the weight
grade — tiling would help fp4, but it starts ~30× behind on albedo);
device decode throughput for packed asset formats (PC job, needs
Cory's word).
