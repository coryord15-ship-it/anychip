# #15 — The ungraded game data: geometry, skinning, animation, SDF graded

**Simulation-grade, Joe-side (this VM), Dec 31, 2026.** Queue #15: give the
four ungraded game-data classes the same asset-grading treatment #7
(`RESULTS-asset-grade.md`) gave textures — representation error vs
bits-per-element across the encodings that make sense per class, and a
recommended floor encoding per class.

Script: `wave4/grade_ungraded.py`; full numbers:
`wave4/results-wave4-15.json`. Pure numpy, seeded
(`default_rng(20261231)`), no PC, no GPU.

**ALL DATA IS SYNTHETIC — stated plainly, per class:**

| Class | Synthetic sample | Distribution used |
|---|---|---|
| Geometry positions | Torus (R=3, r=1) 256×128 grid + sinusoid-displaced sphere, 65,536 verts | Smooth parametric surfaces, coords in [−4.3, 4.3], bbox diagonal ≈ 12.15 units |
| Normals | Analytic torus normals + radial sphere normals (same meshes) | Unit vectors, full sphere coverage |
| Skinning weights | 20,000 verts × 4 influences | Gamma(0.7) draws normalized to the simplex, sorted descending — one dominant weight per vertex, like authored weights |
| Animation curves | 600 frames @ 60 fps, 3 scalar channels | Damped-sinusoid mixes: translation (range 3.29), rotation angle (range 1.09 rad), scale (narrow band 0.84–1.16, range 0.33) |
| SDF | 64³ grid over [−2,2]³ (voxel 0.0635) | Analytic smooth-min CSG of sphere (r=1.2) and torus (R=1.1, r=0.45); values in [−1.15, 2.16]; 18,424 voxels in the near-surface band \|d\|<0.1 |

Encodings: fp32 / fp16 / bf16 (native casts), fp8_e4m3 (exact codebook
nearest-neighbour, per-array symmetric scale), int8/int16 uniform
normalized grids, plus class-specific: octahedral normals, renormalized
skinning weights, keyframe+lerp animation. **What this cannot settle:**
authored meshes with hard edges/UV seams, real mocap with sharp
transients, quaternion tracks as such (rotation here is a scalar angle
channel), >4-influence skinning, and production SDF bakes — none of that
real data exists on this VM. Those classes' floors below are floors for
data shaped like the synthetic distributions, and are labelled
provisional where the distribution is doing real work (animation
keyframes especially).

## Geometry positions — int16 normalized is the floor; fp8 is disqualified

RMS position error (max in brackets), bits per vertex; bbox diagonal 12.15:

| Format | bits/vert | RMS | max | RMS % of diag |
|---|---|---|---|---|
| fp32 | 96 | 3.6e-8 | 1.2e-7 | — |
| int16 norm/axis | 48 | **3.2e-5** | 6.1e-5 | 0.00026% |
| fp16 | 48 | 3.0e-4 | 9.8e-4 | 0.0024% |
| bf16 | 48 | 2.4e-3 | 7.8e-3 | 0.020% |
| int8 norm/axis | 24 | 8.0e-3 | 1.6e-2 | 0.066% |
| fp8_e4m3 | 24 | 3.9e-2 | 1.4e-1 | 0.32% |

At equal 48 bits, int16-per-axis beats fp16 by **9.4×** and bf16 by 75×.
At equal 24 bits, int8 beats fp8_e4m3 by **4.8×**, and fp8's max error
(0.14 units on a 12-unit model) is visible mesh damage. Same lesson as
#7's albedo, third data class running: bounded data wants a uniform
grid; fp8's relative grid spends its codes on range positions never use.
**Floor: int16 normalized per-axis (48 bits/vert).** int8 (24 bits) is a
LOD/distant-geometry option only — 0.016-unit max error is a
scale-dependent call, not a general floor.

## Normals — octahedral int8 holds <1° worst-case at 16 bits

Mean angular error in degrees (max in brackets), bits per vertex:

| Format | bits/vert | mean | max |
|---|---|---|---|
| fp32 | 96 | ~0 | ~0 |
| octahedral int16 | 32 | **0.0012°** | 0.0036° |
| fp16 | 48 | 0.0053° | 0.020° |
| bf16 | 48 | 0.043° | 0.156° |
| int8 snorm/component | 24 | 0.175° | 0.360° |
| octahedral int8 | 16 | 0.317° | **0.909°** |
| fp8_e4m3 | 24 | 0.684° | 2.71° |

Octahedral projection is the one class-specific encoding that earns its
keep: at **16 bits/vert** its worst texel-equivalent error stays under
1°, and octahedral int16 (32 bits) beats fp16 (48 bits) by 4×. fp8 at
24 bits is worse than both int8 routes at fewer bits — consistent with
#7's normal-map result (RG8 int8, 0.20° max there). **Floor:
octahedral int8 (16 bits/vert)** where the pipeline supports it;
**int8 snorm per-component (24 bits)** as the no-new-code path — same
pick family as #7's RG8 verdict.

## Skinning weights — uint8 + renormalize; fp8 breaks the simplex

Per-row L1 error (4 weights), row-sum error max; joint indices add a
constant 32 bits/vertex (4× uint8) to every row:

| Format | weight bits | total bits | L1/row | max comp | row-sum err |
|---|---|---|---|---|---|
| fp32 | 128 | 160 | 2.1e-8 | 3.0e-8 | 5.0e-8 |
| fp16 | 64 | 96 | 1.8e-4 | 2.4e-4 | 3.8e-4 |
| int8 norm + renorm | 32 | 64 | **3.7e-3** | 5.1e-3 | **0** (exact) |
| int8 norm, raw | 32 | 64 | 3.9e-3 | 2.0e-3 | 3.9e-3 |
| fp8_e4m3 | 32 | 64 | 2.3e-2 | 3.6e-2 | **5.4e-2** |
| bf16 | 64 | 96 | 1.4e-3 | 2.0e-3 | 3.2e-3 |

fp8_e4m3 is the only 32-bit entry whose decoded rows stop summing to 1
by a visible margin (5.4% worst row) — on skinning that is a volume-loss
artifact, not rounding noise. int8 with a decode-time renormalize makes
the row sum exact and costs nothing. (Honest note: "int8 norm + renorm"
and "uint8 grid + renorm" measured *identical* — on [0,1] simplex data
they are the same encoding; listed once in the JSON under both names.)
**Floor: uint8 weights + renormalize on decode (64 bits/vertex total
with indices).** fp16 (96 total) only if a pipeline refuses the renorm
step.

## Animation curves — int16 dense; keyframes beat dense fp8 at half the bits

RMS error as % of channel range (bits per sample per channel):

| Format | bits | Translation | Rotation | Scale |
|---|---|---|---|---|
| fp32 | 32 | ~0 | ~0 | ~0 |
| int16 norm/channel | 16 | **0.00043%** | **0.00045%** | **0.00044%** |
| fp16 | 16 | 0.0059% | 0.0062% | 0.068% |
| bf16 | 16 | 0.045% | 0.050% | 0.55% |
| int8 norm/channel | 8 | 0.112% | 0.114% | 0.114% |
| keyframe int16 /4f + lerp | 4 | 0.304% | 0.117% | 0.297% |
| fp8_e4m3 | 8 | 0.742% | 0.956% | **7.23%** |
| keyframe int16 /8f + lerp | 2 | 1.14% | 0.464% | 1.15% |

int16-per-channel beats fp16 by ~14× at the same 16 bits on every
channel. fp8_e4m3 is worst-in-table everywhere and falls apart on the
scale channel (7.2% of range RMS): values clustered near 1.0 sit on
e4m3's coarsest relative steps — the normals-near-0.5 failure from #7,
again. The honest surprise: **keyframe int16 every 4 frames + lerp at
4 bits/sample beats dense fp8 at 8 bits/sample** on translation and
rotation, because these curves are smooth and interpolation error is
smaller than e4m3's grid error. That result is
distribution-dependent — it is a statement about smooth synthetic
curves, and real mocap with impacts/transients would degrade it; treat
the keyframe floor as provisional until real curve data exists.
**Floor: int16 normalized per channel, dense (16 bits/sample).**
Keyframe int16 /4f + lerp (4 bits/sample) is an acceptable
provisional floor for smooth channels only.

## SDF — split verdict: fp8 wins the surface band, loses the far field

RMS error; band = |d| < 0.1 (18,424 voxels), band RMS also in voxel
units (voxel = 0.0635) — the band is what raymarching and collision
actually read:

| Format | bits/voxel | global RMS | global max | band RMS | band RMS (voxels) |
|---|---|---|---|---|---|
| fp32 | 32 | 2.1e-8 | 1.1e-7 | 1.5e-9 | ~0 |
| fp16 | 16 | 1.8e-4 | 9.7e-4 | 1.2e-5 | 0.00019 |
| int16 norm/volume | 16 | 1.5e-5 | 2.5e-5 | 1.5e-5 | 0.00024 |
| bf16 | 16 | 1.4e-3 | 7.6e-3 | 9.4e-5 | 0.0015 |
| fp8_e4m3 | 8 | 2.3e-2 | **7.7e-2** | **1.5e-3** | **0.024** |
| int8 norm/volume | 8 | 3.7e-3 | 6.5e-3 | 3.7e-3 | 0.058 |

The one class where fp8 is not simply last: at 8 bits its relative grid
is *finer than int8's uniform grid near zero*, so in the surface band it
wins (0.024 vs 0.058 voxels of surface displacement — both sub-voxel,
both fine). But its far-field max error is 12× int8's (0.077 vs
0.0065), and far-field values are what raymarch step-sizing and
empty-space skipping trust — a 0.077 error can put a "safe" step inside
a surface. int16/volume matches fp16 in the band at the same bits and
caps global max error 39× tighter. **Floor: int16 normalized per
volume (16 bits/voxel).** int8/volume (8 bits) is acceptable for
band-only consumers (collision narrow-phase); fp8_e4m3 only if the
consumer provably never trusts far-field magnitudes — no such consumer
was graded here, so fp8 gets no floor.

## Verdict for SYOPHYTE — floors per class

- **Geometry positions: int16 normalized per-axis, 48 bits/vert.**
  int8 for LOD only; fp8 disqualified; fp32 unnecessary.
- **Normals: octahedral int8, 16 bits/vert** (int8 snorm 24 bits as
  the no-new-code path) — extends #7's RG8 verdict, cheaper.
- **Skinning weights: uint8 + decode renormalize, 64 bits/vert total**
  (incl. joint indices). fp8 disqualified — it breaks the simplex.
- **Animation: int16 normalized per channel, 16 bits/sample dense.**
  Keyframe int16 /4f + lerp (4 bits) provisional for smooth channels.
- **SDF: int16 normalized per volume, 16 bits/voxel.** int8 for
  band-only use; fp8 no floor (band win, far-field loss).
- **Cross-class pattern, fourth time now (#7 ×3, here ×4): the weight
  ladder's float formats lose to uniform integer grids on every
  bounded game-data class.** fp8_e4m3 — the weight crown — wins no
  class outright and is disqualified in two. Formats are per-data-class
  picks; nothing here touches the weight pipeline.

**What nobody checked:** real authored/production data of any class
(none exists on this VM — every number above is synthetic-distribution
truth, not asset truth); quaternion rotation tracks; >4 skinning
influences; hard-edged meshes (int16 positions across a UV seam /
split-vertex boundary); keyframe encodings on transient-heavy curves;
SDF consumers' actual far-field tolerance; decode throughput of any
encoding (PC job, needs Cory's word); rendered/visual verdict (Cory's
eyes).
