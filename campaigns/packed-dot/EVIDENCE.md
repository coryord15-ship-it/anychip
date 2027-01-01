# Packed-dot evidence — INT8 sdot 182.7 Gelem/s, FP4 E1M2 173.9 Gelem/s

Committed Jan 1, 2027 (battery session 1, Grok verification item 4) so the
two packed-dot headline numbers carry committed raw evidence instead of
resting on a workspace-only results file.

## Files

- `results-packeddot.json` — the raw job output: per-device decode checks
  (0 mismatches) and per-variant throughput for all three devices.
- `results-census.json` — the raw device-census output (int-dot feature,
  cooperative-matrix enumeration, incl. the 56-byte-stride correction).
- `RESULTS-packeddot.md` — the session writeup (verdict vs the
  pre-registered bar, caveats, NOT-CHECKED list).

## Boundary fields

- **Job:** 20261226-090558-anychip-packed-dot-v2 (exit 0); census jobs
  20261226-085331 / -085625 / -085737. **Date:** Dec 26, 2026.
- **Lane:** Vulkan compute shaders (packed-dot v2 harness,
  vulkan_batchA). **Driver stack: the Windows AMD driver** — the
  feature/device-creation evidence in the census is Windows-stack
  evidence; the same lane on Linux RADV is a separate measurement
  (the battery's C1 Vulkan harness found `VK_EXT_shader_float8` on
  RADV, Jan 1, 2027 — a different stack state, not a contradiction).
- **Devices:** RX 9070 XT (gfx1201), RX 5700 XT (gfx1010), Radeon
  Graphics iGPU — all three rows are in the raw JSON.
- **Shape:** batched dot 1024×4096×8, the batch-A stream; bar was
  fp32's 108.9 Gelem/s from batch A.
- **Headline cells (9070 XT):** `int8_sdot` (OpSDotKHR) = **182.7
  Gelem/s**; `v2_fp4_e1m2` (LUT decode) = **173.9 Gelem/s**. Both
  values appear verbatim in `results-packeddot.json`
  (`devices[match=9070].throughput`).
- **Toolchain note:** glslangValidator 15.1.0 could not emit sdot from
  GLSL; the sdot module was built by binary-patching a placeholder
  kernel (OpIMul → OpSDotKHR + capabilities), spirv-val clean.
- **Correctness:** LUT decode bit-exact (0 mismatches, all devices);
  int8 liveness dot equals the host int64 anchor exactly.

AI-assisted (Muse).
