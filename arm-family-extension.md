# ARM family extension — dtype registry v3 (Dec 12, 2026)

the project owner's go, Dec 12 2026 08:53 EST: the registry's CPU family was x86-only
(x87 fp80, AVX-512 FP16/BF16/VNNI, AMX tiles); ARM appeared only as
provenance text (FP8 co-proposer, MX alliance member). The tool aims at
ANY processor, so ARM is now a first-class family in
`dtype_registry.json`: **39 → 52 entries**, schema unchanged (v1),
version note updated to v3. `house_types.json` untouched (md5
`4c090f0130ed66d12a73fd97b38df807`, identical before/after).

## Entries added (13, all domain "cpu", no hip_name — the non-ROCm convention)

| name | kind / anatomy | created_for (one line) |
|---|---|---|
| `neon_int8_vector` | composite, 16×int8 = 128b | NEON (Armv7-A) gave Arm cores a fixed 128-bit SIMD engine for media/DSP; the int8 view became the base vector for quantised ML. |
| `neon_fp16_vector` | composite, 8×fp16 = 128b | NEON's half-precision view — storage/conversion until Armv8.2-A FEAT_FP16 added native fp16 arithmetic for ML/graphics bandwidth. |
| `neon_fp32_vector` | composite, 4×fp32 = 128b | The original NEON float view: media/graphics/DSP acceleration on Armv7-A/Armv8-A application processors. |
| `neon_fp64_vector` | composite, 2×fp64 = 128b | AArch64 added an fp64 view so 64-bit Arm cores vectorise double precision in the same register file (Armv7 NEON had none). |
| `fp16_arm_alt` | float, 1/5/10 = 16b, **historical** | Arm's alternative half format (control-register bit): exponent 31 encodes normals 65536–131008 instead of inf/NaN — extra finite range for graphics/media when non-finite values were expendable. |
| `arm_int8_dot_vector` | composite, 16×int8 = 128b | FEAT_DotProd (optional from Armv8.1, mainstream Armv8.2-A): UDOT/SDOT do the 4-way int8 dot product into int32 lanes in one instruction — the int8 GEMM/conv inner loop CPU inference was bottlenecked on. |
| `arm_bf16_dot_vector` | composite, 8×bf16 = 128b | FEAT_BF16 (mandatory from Armv8.6-A): BFDOT/BFMMLA bring bf16 NN matrix multiply to Arm CPUs with fp32 accumulation. |
| `sve_fp32_vector` | composite, 4×fp32 = 128b **minimum** | SVE breaks the fixed-width trap: implementation-chosen 128–2048-bit vectors, vector-length-agnostic code, predicates instead of tail loops; HPC-driven (Fujitsu A64FX, 512-bit, Fugaku). |
| `sve_fp64_vector` | composite, 2×fp64 = 128b **minimum** | SVE's fp64 view: the same HPC binary runs at 128-bit widths or A64FX's 512 bits (8 lanes) with no recompilation. |
| `sme_za_tile_fp32` | composite, 64×fp32 = 2048b at min SVL | SME gives the core a matrix engine: the 2-D ZA array holds an output tile while FMOPA outer products accumulate into it in Streaming SVE mode. Recorded at the 128-bit minimum SVL (16×16 bytes); ZA scales as (SVL/8)² bytes. Notes carry FEAT_SME_F64F64 and the SME2 FP8 features (F8F32/F8F16). |
| `mve_int8_vector` | composite, 16×int8 = 128b | Helium (MVE, Armv8.1-M): NEON-style 128-bit SIMD for Cortex-M microcontrollers, reusing the FPU register file as Q0–Q7 to fit an MCU area/power budget (MVE-I). |
| `mve_fp16_vector` | composite, 8×fp16 = 128b | MVE-F's half-precision view: fp16 DSP/tiny-ML on Cortex-M55/M85 without fixed point or a bigger core. |
| `mve_fp32_vector` | composite, 4×fp32 = 128b | MVE-F's single-precision view: vector fp32 DSP for microcontrollers that previously had only a scalar FPU. |

SVE modeling note: SVE types are *sizeless* — the registry records the
architectural minimum width (128 bits) and each SVE entry's anatomy
carries `vector_length_bits: "128..2048 in multiples of 128, chosen by
the implementation"`, with real shipping widths (128 N2 / 256 V1 /
512 A64FX) in the notes. Same spirit as the AMX rows, which record the
maximum tile.

## Existing entries enriched (additive only)

- `fp8_e4m3` and `fp8_e5m2`: +2 sources each — Arm's FP8 blog series
  (Part 1: OFP8 in the Armv9 ISA and the **FPMR** register, which
  selects each operand's E4M3/E5M2 interpretation at run time; Part 2:
  FEAT_FP8 / FP8FMA / FP8DOT4 / F8F32MM and SME F8F32/F8F16). All other
  fields verified byte-identical to the pre-extension file.
- **No separate `arm_fp8` row was created.** The encodings on Arm are
  exactly the OFP8 encodings the generic entries already describe
  (bias 7/15, max 448/57344 — Arm's own table agrees). The Arm-specific
  facts (FPMR runtime format selection, the feature family spanning
  NEON/SVE/SME2, SME FP8 outer products into ZA) live in the enriched
  sources and in `sme_za_tile_fp32`'s notes rather than in a duplicate
  anatomy row. All 37 other existing entries verified unchanged.

## Sources fetched (every new entry cites from this list)

- Wikipedia: ARM architecture family — https://en.wikipedia.org/wiki/ARM_architecture_family
- Wikipedia: Half-precision floating-point format (incl. the "ARM alternative half-precision" section) — https://en.wikipedia.org/wiki/Half-precision_floating-point_format
- Lattice QCD on upcoming Arm architectures, arXiv:1904.03927 (SVE VLA design, A64FX) — https://arxiv.org/pdf/1904.03927
- Arm Learn: SME Insights — https://learn.arm.com/insights/sme
- Arm Community blog: Arm Scalable Matrix Extension introduction — https://developer.arm.com/community/arm-community-blogs/b/architectures-and-processors-blog/posts/arm-scalable-matrix-extension-introduction
- Arm Support: Feature names in A-profile architecture (FEAT_SME/F64F64) — https://support.arm.com/documentation/109697/2025_12/Feature-descriptions/The-Armv9-2-architecture-extension
- Arm Support: Feature names (FEAT_DotProd definition) — https://developer.arm.com/documentation/109697/2026_03/Feature-descriptions/The-Armv8-4-architecture-extension
- Arm A64 ISA documentation: BFDOT (vector) — https://developer.arm.com/documentation/ddi0602/2026-09/SIMD-FP-Instructions/BFDOT--vector---BFloat16-dot-product-to-single-precision--vector--
- Arm Architecture Registers: ID_AA64ISAR1_EL1 (BF16 field; mandatory from Armv8.6) — https://support.arm.com/documentation/ddi0595/2020-12/AArch64-Registers/ID-AA64ISAR1-EL1--AArch64-Instruction-Set-Attribute-Register-1
- Arm Community blog (2019): BFloat16 processing for Neural Networks on Armv8-A — https://developer.arm.com/community/arm-community-blogs/b/ai-blog/posts/bfloat16-processing-for-neural-networks-on-armv8_2d00_a
- Apache TVM RFC: quantized convolution through dot-product (UDOT/SDOT) — https://discuss.tvm.apache.org/t/rfc-accelerate-quantized-convolution-through-dot-product/7873
- Community reference: Kernels — Where the Time Actually Goes (SDOT worked kernel) — https://ai.usamah.me/kernels
- Arm Community blog: Introduction to Arm FP8 formats, Part 1 — https://developer.arm.com/community/arm-community-blogs/b/architectures-and-processors-blog/posts/part-1-introduction-to-arm-fp8-8-bit-floating-point-formats
- Arm Community blog: FP8 Instructions for Arm Advanced SIMD, SVE, and SME, Part 2 — https://developer.arm.com/community/arm-community-blogs/b/architectures-and-processors-blog/posts/part-2-fp8-instructions-for-arm-advanced-simd-sve-and-sme
- Arm white paper: Powering Edge Through Armv8.1-M Features (MVE/Helium) — https://developer.arm.com/documentation/107564/0100/Introduction/M-Profile-Vector-Extension--Helium-
- Arm Support: Helium technology overview — https://support.arm.com/architectures/helium

## Tests

- `tests/test_dtype_registry.py`: **239 → 373 pass, 0 fail.** The
  generic per-entry loops auto-covered the new rows (+52); a new v3
  section (+82) checks ARM presence/domain/no-hip_name/fetched-source
  shape for all 13, NEON/MVE lane anatomies, the alternative-half
  historical marking and its fp16 range-peer sanity, DotProd/BF16 dot
  anatomies and aliases, SVE minimum-width + stated 128..2048 range,
  the SME ZA tile geometry, the fp8 Arm-source enrichment, and a
  refusal case (ARM entry with empty sources).
- Full kit run, all green: capability_table 30/30, format_simulator
  42/42, type_design 50/50, type_profiler 39/39, type_sweep 31/31, and
  every other suite in `tests/` passes (several are silent-on-success,
  exit-code style: conductor, detector, lib_build, playbook — all
  exit 0).
- `capability_table.py`: docstring-only addition — ARM CPUs are
  cpu-kind devices whose profiles reference the registry's ARM family
  rows. No restructuring (kinds remain gpu/cpu, which already covers
  Arm parts).

## Deliberately left out, and why

- **No `arm_fp8` duplicate rows** — see above; encodings are OFP8's.
- **No SVE int8 / SVE2-specific rows** — SVE2 is the same length-agnostic
  model widened to integer/string/crypto domains; it is covered in the
  SVE entries' notes rather than as near-duplicate anatomies.
- **No separate SME2 tile row** — SME2 extends the same ZA model
  (multi-vector ops, FP8 features); covered in `sme_za_tile_fp32`'s
  notes and the fp8 source enrichment.
- **No Arm scalar fp32/fp64 rows** — they are the generic IEEE entries,
  per the brief; nothing Arm-specific to add.
- **FEAT_I8MM (SMMLA matrix instructions)** — surfaced during research
  as the int8 successor to DotProd; not in the brief's list, and its
  tile anatomy overlaps the SME story. Candidate for a future row if
  the project owner wants the NEON matrix family completed.
