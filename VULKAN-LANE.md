# The Vulkan lane — measured Dec 14, 2026

AnyChip's capability matrix (`CAPABILITY-MATRIX.md`) grades *data
types* per device through the ROCm/HIP stack. This file records a
different kind of capability, measured the same way — by running it,
not assuming it: **the llama.cpp Vulkan backend (ggml-vulkan) on Mesa
RADV as a complete inference lane** for the two discrete cards on the
reference rig. Machine-readable copy: `vulkan-lane.json` in this repo.
Launch profile: `launch-profiles/qtip-vulkan.sh`.

Rig and stack: Ryzen 9 9900X3D; RX 9070 XT (gfx1201, 16 GB); RX 5700 XT
(gfx1010, 8 GB). llama.cpp @ f7c9e79 — identical source for both
backends. HIP side: ROCm 7.2.4 with the corrected hipBLASLt pick tables
+ `TENSILE_AUTO_GSU_ALGO=1`. Vulkan side: Mesa RADV 25.2.8, Vulkan
1.4.318, stock packages, no side prefixes. Method: llama-bench with
backends alternated within one session, 3 rounds per card; every run
pinned to one card and name-asserted (18/18 passed); iGPU excluded by
pinning, never measured. Full record: `VULKAN-COMPARISON.md` in the
rx5700xt-rocm repo.

## Measured results

Qwen2.5-0.5B-Instruct Q4_K_M, llama-bench pp128 / tg32:

| Device | Vulkan | HIP | Reading |
|---|---|---|---|
| gfx1010 (5700 XT) | pp 5,382 / tg 395.0 t/s | pp 2,339 / tg 342.2 t/s | **Vulkan: pp 2.30×, tg +15%** (HIP side reproduces its on-record baseline 2,368 / 342 — clean session) |
| gfx1201 (9070 XT) | pp 9,966 / tg 406.4 t/s | pp 11,143 / tg 378.0 t/s (fresh recheck) | **Parity** — HIP pp +12%, Vulkan tg +7.5%. The interleaved HIP rounds degraded under back-to-back load while Vulkan stayed flat; the recheck basis is labeled, not hidden |

Qwen2.5-3B-Instruct Q8_0, tg128, gfx1201 only:

| Vulkan | HIP (interleaved) | HIP (earlier survey) |
|---|---|---|
| **148.23 t/s** | 112.06 t/s | 115.22 ± 0.09 t/s |

**Vulkan +32% over the same-session interleaved HIP run** — a clean
same-session ratio (the interleaved HIP numbers agree with the
survey's).

Correctness: a greedy spot-check (fixed prompt, temp 0) on both cards
× both backends produced the identical continuation on all four runs.
The lane's output matches the HIP lane's output token-for-token on the
spot-check.

## Capability facts the lane probe reported (quoted, not inferred)

From ggml-vulkan's own device listing on this stack:

- gfx1201: fp16: 1, warp size 64, matrix cores: KHR_coopmat, 16,304 MiB
- gfx1010: fp16: 1, warp size 32, matrix cores: **none**, 8,176 MiB
- **bf16: 0 and int dot: 0 on BOTH cards** — RADV does not expose
  shader bf16 or integer dot product here, so ggml-vulkan's bf16 and
  int-dot fast paths are closed on this stack. The wins above were
  posted with those paths closed. (This is a capability *absence
  reported by the backend's own probe*, recorded the way this repo
  records absences: from the failed/absent probe output, not from
  argument.)
- RADV prints its own standing warning: "radv is not a conformant
  Vulkan implementation, testing use only."

## Costs and limits, measured

- **Cold-start tax:** first load of a model pays a one-time
  shader-compile warm-up (~13 s wall for the 0.5B, ~78 s wall for the
  3B). Rates above are warm; a server left up pays it once.
- **Session sensitivity (HIP side):** the 9070's HIP numbers degraded
  under sustained back-to-back interleaved load in a way Vulkan's did
  not. Scheduling note for mixed-backend sessions, recorded as
  observed.
- Network watch during every run: zero non-loopback destinations.

## Why this lane matters to AnyChip

The 5700 XT is a card the native stack's library tables abandoned —
stock rocBLAS ships no gfx1010 Tensile data at all. The Vulkan lane
does not consult those tables: it compiled its own shaders and ran the
card at full dignity, faster than the native backend on prompt
processing by 2.3×, with zero from-source library work. A backend that
works on both discrete cards today — and wins on the forgotten one —
is the portability lane: when the native stack has no answer for a
device, measure this lane before concluding the device can't run.
