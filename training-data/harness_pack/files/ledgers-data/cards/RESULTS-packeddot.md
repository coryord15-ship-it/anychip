# AnyChip card 12 — packed-dot shader v2 (Dec 26, 2026)

Job `20261226-090558-anychip-packed-dot-v2`, exit 0. Census jobs
`20261226-085331` / `-085625` / `-085737` (device enumeration). Raw
results: `results-packeddot.json`, `results-census.json`.

## Census (from the devices themselves)

| device | subgroup | int dot feature | coop matrix |
|---|---|---|---|
| RX 9070 XT (idx 0) | 64, full ops | **true** | enumerated, **not usable** |
| Radeon Graphics iGPU (idx 1) | 64, full ops | true* | enumerated, **not usable** |
| RX 5700 XT (idx 2) | 64, full ops | true* | enumerated, **not usable** |

Cooperative matrix: `VK_KHR_cooperative_matrix` configs enumerate
(22 on the 9070 XT, 11 each on iGPU/5700 XT; all 16×16×16, subgroup
scope; f16, u8/s8, plus bf16 and e4m3/e5m2-NV on the 9070) BUT
`cooperativeMatrixSupportedStages` = 0 and the Features2
`cooperativeMatrix` bit reads **false** on every card. The coopmat
fast path is closed on this Windows AMD driver stack — recorded from
the probe, not assumed.

\* int dot: the properties bit reads true on all three, but device
creation with the feature enabled is **authoritative**: it succeeded
only on the 9070 XT. The 5700 XT and iGPU return
VK_ERROR_FEATURE_NOT_PRESENT (-8). So the sdot path is 9070-only in
practice; the other two cards use the LUT path.

## Verdict vs the pre-registered bar — CLEARED

Bar: beat fp32's 108.9 Gelem/s (batch A, 9070 XT, batched dot
1024×4096×8) with at least one packed format, correctness matched to
batch A. Same-session v1 fp32 reference: 98.9 Gelem/s.

| 9070 XT variant | Gelem/s | vs bar |
|---|---|---|
| **int8 sdot (OpSDotKHR)** | **182.7** | 1.68× |
| v2 fp4_e1m2 (LUT) | 173.9 | 1.60× |
| v2 fp8_e5m2 (LUT) | 164.1 | 1.51× |
| v2 fp4_e2m1 (LUT) | 160.3 | 1.47× |
| v2 fp8_e3m4 (LUT) | 148.1 | 1.36× |
| v2 fp8_e4m3 (LUT) | 116.1 | 1.07× |
| v1 fp32 (same session) | 98.9 | — |
| v1 fp8_e4m3 scalar (batch A path) | 42.3 | — |

**The packed-speed question does NOT close.** The v1 loss was the
naive scalar unpack, exactly as suspected: one packed word per thread
+ register LUT decode + the same fp32 tree beats fp32 on every
format, and the hardware int-dot path is fastest of all. v2 is
2.7–4.3× faster than v1's scalar unpack at the same format.

Correctness: LUT decode is bit-exact — **0 mismatches** on all three
devices across batch A's synthetic sets, and v2's fp8_e4m3 dot sink
is bit-identical to v1's scalar path on every device. The int8 liveness
dot equals the host int64 anchor exactly (rel err 0.0); int8 element
rel RMS on the throughput streams: 0.0122 (A) / 0.0084 (B) — better
than fp8_e4m3's element error, though graded on a different metric
than batch A's dot grade.

Other cards (LUT path): 5700 XT fp32 40.7 → fp4_e2m1 91.9, fp8_e3m4
75.5; iGPU fp32 11.9 → fp4_e2m1 21.1, fp8_e5m2 16.2. Packed beats
fp32 everywhere, not just on the flagship.

## Honest caveats

- The fp4 legs' speed is real but their values on this stream are
  the batch A collapse (sink 0.0 — σ=0.05 values quantize to ~zero
  bare). fp4 speed only matters with per-block scales — that is
  card 13's question. The usable-error speed winners are fp8_e4m3
  (116.1, batch A error 0.0294) and int8 sdot (182.7).
- Toolchain note: glslangValidator 15.1.0 cannot emit sdot from GLSL
  and spirv-as rejects the packed-format text token, so the sdot
  module was built by binary-patching a placeholder kernel
  (OpIMul → OpSDotKHR + capabilities); spirv-val passes and the
  hardware executed it exactly.
- Census AMD quirk: the driver writes
  VkCooperativeMatrixPropertiesKHR at a 56-byte stride, not the
  spec's 48 — the first census parse was garbage and was redone from
  the raw hex dump.

NOT CHECKED: coopmat via a different driver/OS (Linux ROCm Vulkan
may differ); sdot with signed×unsigned mixes; fp8 via any hardware
float path (none exposed); power draw under the v2 kernels.
