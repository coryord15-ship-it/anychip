# Silicon report card — AMD Ryzen 9 9900X3D

- Device query: `9900x3d`
- Arch: `zen5`
- Spec file: `specs/ryzen-9-9900x3d.json`
- Profile: `chips/amd/cpu-package-0/profile.json`
- Generated: 2027-01-01
- Stack: ROCm 7.2.4; driver=in-tree amdgpu (ROCm 7.2.4 usecase install); clang=24
- Stale verdicts: 1

## Tolerance rule

MATCH if |measured-claimed|/|claimed| <= 0.05; BEATS if measured > claimed*1.05; MISSES if measured < claimed*0.95; UNVERIFIED if claimed or measured or evidence is missing, units/kinds cannot be compared, or a hold note applies. Exact identity rows MATCH on equality. Missing data is UNVERIFIED.

Claimed values come only from `specs/` records with a URL and a claims string. A missing measurement is UNVERIFIED, never a guess.

A verdict is STALE when upstream.lock.json differs from the stack the verdict was measured on. Compared fields: ROCm, driver, clang, hipBLASLt tables hash, rocm-libraries commit, host kernel, host CPU. A field is compared only when both sides carry it. Driver strings drop a parenthetical suffix before comparison. A measured verdict with no recoverable stack pin is STALE.

Adapter listing (fixture):
- rocm: AMD Radeon RX 9070 XT gfx1201
- rocm: AMD Radeon RX 5700 XT gfx1010
- vulkan: AMD Radeon RX 9070 XT gfx1201
- vulkan: AMD Radeon RX 5700 XT gfx1010
- cpu: AMD Ryzen 9 9900X3D x86_64

## Compute per format

| Row | Claimed | Measured | Perf/W | Verdict | Expiry | Evidence | Note |
|---|---|---|---|---|---|---|---|
| CPU cores | 12 cores | — | UNVERIFIED | UNVERIFIED | unmeasured | — | upstream.lock.json records the host CPU name 'AMD Ryzen 9 9900X3D' and does not store a measured core count. Left UNVERIFIED. |
| FP32 library GEMM (CPU profile) | null (AMD's Ryzen 9 9900X3D product page does not publish a peak FP32 TFLOPS figure.) | 1.948495383610839 TFLOPS | UNVERIFIED | UNVERIFIED | current | [`chips/amd/cpu-package-0/profile.json`](../chips/amd/cpu-package-0/profile.json) | CPU profile cell. Claimed TFLOPS is unpublished, so UNVERIFIED. |
| FP64 library GEMM (CPU profile) | null | 0.8630053120506092 TFLOPS | UNVERIFIED | UNVERIFIED | current | [`chips/amd/cpu-package-0/profile.json`](../chips/amd/cpu-package-0/profile.json) | CPU profile cell. Claimed TFLOPS is unpublished, so UNVERIFIED. |

Boundary fields for measured cells:

- `lib_fp32`: device=AMD Ryzen 9 9900X3D; driver=None; rocm=None; clang=None; shape=2048^3; date=2026-12-17; source=chips/amd/cpu-package-0/profile.json
- `lib_fp64`: device=AMD Ryzen 9 9900X3D; driver=None; rocm=None; clang=None; shape=2048^3; date=2026-12-17; source=chips/amd/cpu-package-0/profile.json

## Memory hierarchy

| Row | Claimed | Measured | Verdict | Expiry | Evidence | Note |
|---|---|---|---|---|---|---|
| System memory bandwidth | null (AMD's product page lists dual-channel DDR5 and Max Memory Speed 2x1R/2x2R DDR5-5600. It does not publish a GB/s bandwidth number. 89.6 GB/s is a third-party derivation and is not entered as a claimed value.) | — | UNVERIFIED | unmeasured | — | Claimed GB/s unpublished; no in-repo STREAM measurement. |
| L1 cache | 960 KB | — | UNVERIFIED | unmeasured | — | No measured cache-size probe in the repo record. |
| L2 cache | 12 MB | — | UNVERIFIED | unmeasured | — | No measured cache-size probe in the repo record. |
| L3 cache | 128 MB | — | UNVERIFIED | unmeasured | — | No measured cache-size probe in the repo record. |

## Clocks / boost

| Row | Claimed | Measured | Verdict | Expiry | Evidence | Note |
|---|---|---|---|---|---|---|
| Max boost clock | 5500 MHz | — | UNVERIFIED | unmeasured | — | No in-repo sustained CPU clock measurement. |

## Power / efficiency

| Row | Claimed | Measured | Verdict | Expiry | Evidence | Note |
|---|---|---|---|---|---|---|
| Default TDP | 120 W | — | UNVERIFIED | unmeasured | — | No in-repo package-power measurement. |

## Graphics / media

Fed from Phase 6 GPU probe records (`anychip gpu-probes`). Claimed codec rows stay listed. A row with no live measurement is UNVERIFIED. Fixture records are never copied onto this card. Kernel microbenchmarks are not mixed with real-workload numbers.

| Row | Claimed | Measured | Verdict | Expiry | Evidence | Note |
|---|---|---|---|---|---|---|
| iGPU graphics frequency | 2200 MHz | 2200.0 MHz | MATCH | STALE | [`power_state_hold_grades.json`](../power_state_hold_grades.json) | iGPU sustained core clock from power_state_hold_grades.json. Media codec rows are filled from Phase 6 probe records when present. |
| H.264 decode | null (AMD's Ryzen 9 9900X3D product page does not list media codec support.) | — | UNVERIFIED | unmeasured | — | No live Phase 6 probe record for this row. Left UNVERIFIED. Live run is the owner's step. |
| AV1 decode | null (AMD's Ryzen 9 9900X3D product page does not list media codec support.) | — | UNVERIFIED | unmeasured | — | No live Phase 6 probe record for this row. Left UNVERIFIED. Live run is the owner's step. |

Boundary fields for measured cells:

- `igpu_clock`: device=AMD Radeon(TM) Graphics (iGPU); driver=ADL PMLog (Windows record); rocm=None; clang=None; shape=None; date=2026-12-26; source=power_state_hold_grades.json

## Exposure gaps

Fed from `anychip gaps` / `exposure_gaps.py`. Three levels per instruction family: silicon/ISA, compiler (device-pass `__has_builtin` / compile-and-emit), shipping library. Left-on-the-table is UNVERIFIED unless raw and library throughputs share kind and unit. Ranked by measured left-on-the-table ratio, then UNVERIFIED.

| Rank | Family | Silicon | Compiler | Library | Left on table | Verdict | Expiry | Evidence | Note |
|---|---|---|---|---|---|---|---|---|---|
| 1 | MFMA (v_mfma) | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |
| 2 | MMAC (v_mmac) | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |
| 3 | Sparse MFMA (v_smfmac) | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |
| 4 | SWMMAC 2:4 sparse (11 _w32 variants) | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |
| 5 | FP16 SWMMAC f16 (effective, 2:4 sparse) | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |
| 6 | FP8 SWMMAC fp8_fp8 (effective, 2:4 sparse) | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |
| 7 | INT4 SWMMAC iu4 K=64 (effective, 2:4 sparse) | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |
| 8 | INT8 SWMMAC iu8 (effective, 2:4 sparse) | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |
| 9 | WMMA dense (v_wmma) | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |
| 10 | FP16 WMMA f16 | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |
| 11 | INT4 WMMA iu4 | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |
| 12 | INT8 WMMA iu8 | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | unmeasured | — | silicon UNVERIFIED. compiler UNVERIFIED (device pass). library UNVERIFIED. left on table UNVERIFIED (raw-path throughput missing from repo evidence). CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. CPU device: AMDGPU matrix instruction families are not applicable; no CPU SIMD exposure census in the repo record. upstream none in findings-ledger.json. duplicate-search placeholder; nothing posted |

## Platform

Fed from Phase 8 platform probe records (`anychip platform-probes`). Rows with no live measurement are UNVERIFIED. Fixture records are never copied onto this card. Owner rig: ASRock RX 9070 XT Taichi with a 12V-2x6 connector. Millisecond-scale power transients are relevant to connector stress only when the sensor's recorded update interval is itself millisecond-scale. A slower sensor is never reported as ms-scale.

| Row | Measured | Verdict | Evidence | Note |
|---|---|---|---|---|
| PCIe link gen/width | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| DMA H2D pinned | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| DMA H2D pageable | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| DMA D2H pinned | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| DMA D2H pageable | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| DMA H2D pinned latency | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| NVMe read throughput | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| USB4 read throughput | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Idle power draw | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. On the owner's Windows driver, ADL PMLog sensor 23 (power) was not exposed on the RX 9070 XT. Linux hwmon may differ; the live run records whichever power nodes are actually present. |
| Peak sampled power | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. On the owner's Windows driver, ADL PMLog sensor 23 (power) was not exposed on the RX 9070 XT. Linux hwmon may differ; the live run records whichever power nodes are actually present. |
| Power ramp | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. On the owner's Windows driver, ADL PMLog sensor 23 (power) was not exposed on the RX 9070 XT. Linux hwmon may differ; the live run records whichever power nodes are actually present. |
| Power sensor update interval | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. On the owner's Windows driver, ADL PMLog sensor 23 (power) was not exposed on the RX 9070 XT. Linux hwmon may differ; the live run records whichever power nodes are actually present. |
| Edge temperature | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Junction / hotspot temperature | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Memory temperature | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Throttle onset / behavior | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Clean recovery after hang/reset | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |
| hipMemcpy2DAsync hang repro present | — | UNVERIFIED | — | No live Phase 8 platform record for this row. Left UNVERIFIED. Live run is the owner's step. |

## Unit variation

Fed from Phase 9 sample records (`anychip samples`) and the read-only enabled-unit census (`anychip census`). Same-SKU spread covers clock, voltage, leakage proxy (power at the observed clock and voltage), and throughput. Rows with no live measurement are UNVERIFIED. Fixture records are never copied onto this card. Owner standing rule: for any chip, a function it lacks natively gets an emulation path (probe, test, build, emulate), packaged through the Phase 4 fix-pack system for the relevant upstream repo. Nothing posts without owner approval. If a census or sensor path is missing, record a wall and use a fallback reader when a legitimate read-only alternative exists.

| Row | Measured | Verdict | Evidence | Note |
|---|---|---|---|---|
| Sample count | — | UNVERIFIED | — | No live Phase 9 sample or census record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Clock spread (mean / stdev / min / max / p50) | — | UNVERIFIED | — | No live Phase 9 sample or census record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Voltage spread (mean / stdev / min / max / p50) | — | UNVERIFIED | — | No live Phase 9 sample or census record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Leakage proxy spread (power at observed clock/voltage) | — | UNVERIFIED | — | No live Phase 9 sample or census record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Throughput spread | — | UNVERIFIED | — | No live Phase 9 sample or census record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Enabled units (CUs or cores) | — | UNVERIFIED | — | No live Phase 9 sample or census record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Enabled WGPs (GPU) or CCDs (CPU) | — | UNVERIFIED | — | No live Phase 9 sample or census record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Enabled shader engines | — | UNVERIFIED | — | No live Phase 9 sample or census record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Fused-off units versus SKU claim | — | UNVERIFIED | — | No live Phase 9 sample or census record for this row. Left UNVERIFIED. Live run is the owner's step. |
| Owner census expectation | — | UNVERIFIED | — | No owner census expectation is recorded for this SKU. |

## Question coverage

Phase 12 question coverage per format: asked / answered / wall. Asked counts come from the expander. Answered stays 0 and every row stays UNVERIFIED until a live run. Walls are results. When the committed catalog is absent the expander uses fixture question text, never as a measurement.

Catalog source: fixture question text (committed catalog files are absent). Not a measurement.

Asked 124492 / answered 0 / wall 0. Verdict: UNVERIFIED.

| Format | Asked | Answered | Wall | Verdict |
| --- | --- | --- | --- | --- |
| fp64 | 1865 | 0 | 0 | UNVERIFIED |
| fp32 | 1865 | 0 | 0 | UNVERIFIED |
| fp16 | 1865 | 0 | 0 | UNVERIFIED |
| bf16 | 1865 | 0 | 0 | UNVERIFIED |
| int4 | 1783 | 0 | 0 | UNVERIFIED |
| int8 | 1783 | 0 | 0 | UNVERIFIED |
| uint8 | 1783 | 0 | 0 | UNVERIFIED |
| int16 | 1783 | 0 | 0 | UNVERIFIED |
| int32 | 1783 | 0 | 0 | UNVERIFIED |
| uint32 | 1783 | 0 | 0 | UNVERIFIED |
| int64 | 1783 | 0 | 0 | UNVERIFIED |
| complex_fp16 | 1865 | 0 | 0 | UNVERIFIED |
| complex_fp32 | 1865 | 0 | 0 | UNVERIFIED |
| complex_fp64 | 1865 | 0 | 0 | UNVERIFIED |
| fp80_x87 | 1865 | 0 | 0 | UNVERIFIED |
| fp128 | 1865 | 0 | 0 | UNVERIFIED |
| decimal32 | 1865 | 0 | 0 | UNVERIFIED |
| decimal64 | 1865 | 0 | 0 | UNVERIFIED |
| decimal128 | 1865 | 0 | 0 | UNVERIFIED |
| avx512_fp16_vector | 1783 | 0 | 0 | UNVERIFIED |
| cpu_bf16_dot_vector | 1783 | 0 | 0 | UNVERIFIED |
| cpu_int8_vnni_vector | 1783 | 0 | 0 | UNVERIFIED |
| amx_tile_int8 | 1783 | 0 | 0 | UNVERIFIED |
| amx_tile_bf16 | 1783 | 0 | 0 | UNVERIFIED |
| uint16 | 1783 | 0 | 0 | UNVERIFIED |
| uint64 | 1783 | 0 | 0 | UNVERIFIED |
| neon_int8_vector | 1783 | 0 | 0 | UNVERIFIED |
| neon_fp16_vector | 1783 | 0 | 0 | UNVERIFIED |
| neon_fp32_vector | 1783 | 0 | 0 | UNVERIFIED |
| neon_fp64_vector | 1783 | 0 | 0 | UNVERIFIED |
| fp16_arm_alt | 1865 | 0 | 0 | UNVERIFIED |
| arm_int8_dot_vector | 1783 | 0 | 0 | UNVERIFIED |
| arm_bf16_dot_vector | 1783 | 0 | 0 | UNVERIFIED |
| sve_fp32_vector | 1783 | 0 | 0 | UNVERIFIED |
| sve_fp64_vector | 1783 | 0 | 0 | UNVERIFIED |
| sme_za_tile_fp32 | 1783 | 0 | 0 | UNVERIFIED |
| mve_int8_vector | 1783 | 0 | 0 | UNVERIFIED |
| mve_fp16_vector | 1783 | 0 | 0 | UNVERIFIED |
| mve_fp32_vector | 1783 | 0 | 0 | UNVERIFIED |
| ternary | 1783 | 0 | 0 | UNVERIFIED |
| int2 | 1783 | 0 | 0 | UNVERIFIED |
| int1_binary | 1783 | 0 | 0 | UNVERIFIED |
| quire_exact_dot | 1783 | 0 | 0 | UNVERIFIED |
| posit8 | 760 | 0 | 0 | UNVERIFIED |
| posit16 | 760 | 0 | 0 | UNVERIFIED |
| q15_fixed | 1783 | 0 | 0 | UNVERIFIED |
| q31_fixed | 1783 | 0 | 0 | UNVERIFIED |
| gf2_matrix | 283 | 0 | 0 | UNVERIFIED |
| int128 | 1783 | 0 | 0 | UNVERIFIED |
| uint128 | 1783 | 0 | 0 | UNVERIFIED |
| complex_int16 | 1865 | 0 | 0 | UNVERIFIED |
| quat_fp32 | 1783 | 0 | 0 | UNVERIFIED |
| lns16 | 760 | 0 | 0 | UNVERIFIED |
| bfp_block32 | 1831 | 0 | 0 | UNVERIFIED |
| sat_int8 | 1783 | 0 | 0 | UNVERIFIED |
| int256_mod | 1783 | 0 | 0 | UNVERIFIED |
| bf16_stochastic | 1865 | 0 | 0 | UNVERIFIED |
| cross_processor_split | 283 | 0 | 0 | UNVERIFIED |
| nf4 | 1831 | 0 | 0 | UNVERIFIED |
| gptq | 1831 | 0 | 0 | UNVERIFIED |
| awq | 1831 | 0 | 0 | UNVERIFIED |
| exl2 | 1831 | 0 | 0 | UNVERIFIED |
| exl3 | 1831 | 0 | 0 | UNVERIFIED |
| hqq | 1831 | 0 | 0 | UNVERIFIED |
| smoothquant | 1831 | 0 | 0 | UNVERIFIED |
| squeezellm | 1831 | 0 | 0 | UNVERIFIED |
| autoround | 1831 | 0 | 0 | UNVERIFIED |
| aqlm | 1831 | 0 | 0 | UNVERIFIED |
| quip_sharp | 1831 | 0 | 0 | UNVERIFIED |
| qtip | 1831 | 0 | 0 | UNVERIFIED |
| vptq | 1831 | 0 | 0 | UNVERIFIED |
| kivi_kv_asymmetric | 1783 | 0 | 0 | UNVERIFIED |
| rotation_incoherence | 283 | 0 | 0 | UNVERIFIED |

GEMM applicability filter removed 1904 cells (17 non-GEMM types).

Walls are results.

## Phase 13 dtype-matrix families

Phase 13 dtype-matrix families. Each family crosses the dtype registry after the Phase 12 per-type applicability filter. Every row stays UNVERIFIED until a live run. Fixture harness output is not copied onto this card as a measurement.

Scheduler cells after the applicability filter: 2771. Answered: 0. Verdict: UNVERIFIED.

| Family | Asked types | Answered | Wall | Emulated | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Packed SIMD math (v_pk_*) per dtype | 94 | 0 | 0 | 94 | UNVERIFIED |
| Wave64 vs wave32 for WMMA / SWMMAC | 93 | 0 | 0 | 93 | UNVERIFIED |
| Denormal and flush-to-zero mode bits per format and lane | 54 | 0 | 0 | 54 | UNVERIFIED |
| Scale-factor storage dtype: FP32 vs BF16 vs E8M0 | 69 | 0 | 0 | 69 | UNVERIFIED |
| Asymmetric zero-point integer quantization | 37 | 0 | 0 | 37 | UNVERIFIED |
| Conversion throughput for every format pair | 95 | 0 | 0 | 95 | UNVERIFIED |
| LDS bank conflicts by element width | 94 | 0 | 0 | 94 | UNVERIFIED |
| Grouped GEMM for MoE experts, per format | 93 | 0 | 0 | 93 | UNVERIFIED |
| Launch overhead vs kernel time at decode shapes | 94 | 0 | 0 | 94 | UNVERIFIED |
| Reduction-order sensitivity per accumulator dtype | 94 | 0 | 0 | 94 | UNVERIFIED |
| Atomic throughput and determinism per dtype | 94 | 0 | 0 | 94 | UNVERIFIED |
| Shuffle / DPP reductions per dtype | 94 | 0 | 0 | 94 | UNVERIFIED |
| Cache hints (GLC / SLC / nontemporal) x format | 95 | 0 | 0 | 95 | UNVERIFIED |
| KV-cache dtype with K and V tested separately | 94 | 0 | 0 | 94 | UNVERIFIED |
| Rounding-mode matrix per conversion path | 53 | 0 | 0 | 53 | UNVERIFIED |
| Signed x unsigned dot-product mixes | 36 | 0 | 0 | 36 | UNVERIFIED |
| Perf per watt per format at fixed clocks | 93 | 0 | 0 | 93 | UNVERIFIED |
| Host-to-device transfer rate by stored dtype | 95 | 0 | 0 | 95 | UNVERIFIED |
| FMA contraction / fast-math effects per format | 35 | 0 | 0 | 35 | UNVERIFIED |
| 2:4 sparsity metadata patterns x dtype | 93 | 0 | 0 | 93 | UNVERIFIED |
| Output-dtype matrix | 81 | 0 | 0 | 81 | UNVERIFIED |
| Quantized embedding / gather paths | 42 | 0 | 0 | 42 | UNVERIFIED |
| Cost of switching between formats on one GPU | 95 | 0 | 0 | 95 | UNVERIFIED |
| Batch invariance | 93 | 0 | 0 | 93 | UNVERIFIED |
| Data-dependent timing probe | 94 | 0 | 0 | 94 | UNVERIFIED |
| Strix Halo bandwidth-capped roofline model | 93 | 0 | 0 | 93 | UNVERIFIED |

Strix Halo live data: UNVERIFIED until the box exists. The bandwidth-capped model is present; no live numbers are recorded.



## CPU probes / CCD comparison

V-Cache CCD versus standard CCD. Live 9900X3D measurements are the owner's step. Fixture files are labelled FIXTURE DATA and are not 9900X3D measurements. Rows without live data are UNVERIFIED.

| CCD | Role | L3 | Pointer-chase | Copy bandwidth | Verdict |
|---|---|---|---|---|---|
| — | V-Cache CCD | — | — | — | UNVERIFIED |
| — | standard CCD | — | — | — | UNVERIFIED |

OS scheduler hint: games=UNVERIFIED; AI=UNVERIFIED; status=UNVERIFIED. No live 9900X3D measurement file.

Errata: UNVERIFIED. No public AMD revision guide covering Ryzen 9 9900X3D / Granite Ridge was located. Errata listed in the EPYC 9005 Family 1Ah guides 58251 and 58730 are not applied to this SKU.

| Probe family | Measured | Verdict | Evidence | Note |
|---|---|---|---|---|
| Instruction latency/throughput tables | — | UNVERIFIED | — | No live 9900X3D measurement. Left UNVERIFIED. |
| Cache / memory pointer-chase latency | — | UNVERIFIED | — | No live 9900X3D measurement. Left UNVERIFIED. |
| Memory bandwidth per CCD | — | UNVERIFIED | — | No live 9900X3D measurement. Left UNVERIFIED. |
| Core-to-core latency map | — | UNVERIFIED | — | No live 9900X3D measurement. Left UNVERIFIED. |
| AVX-512 cost and clock offset | — | UNVERIFIED | — | No live 9900X3D measurement. Left UNVERIFIED. |
| Wake latency, clock ramp, sustained clocks | — | UNVERIFIED | — | No live 9900X3D measurement. Left UNVERIFIED. |
| Security-mitigation cost per workload | — | UNVERIFIED | — | No live 9900X3D measurement. Left UNVERIFIED. |
| Known errata from cited AMD revision guides | — | UNVERIFIED | [`specs/cpu-errata-9900x3d.json`](../specs/cpu-errata-9900x3d.json) | No public AMD revision guide covering Ryzen 9 9900X3D / Granite Ridge was located. Errata listed in the EPYC 9005 Family 1Ah guides 58251 and 58730 are not applied to this SKU. |
