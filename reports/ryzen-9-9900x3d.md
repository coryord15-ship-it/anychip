# Silicon report card — AMD Ryzen 9 9900X3D

- Device query: `9900x3d`
- Arch: `zen5`
- Spec file: `specs/ryzen-9-9900x3d.json`
- Profile: `profiles/cpu.json`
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
| FP32 library GEMM (CPU profile) | null (AMD's Ryzen 9 9900X3D product page does not publish a peak FP32 TFLOPS figure.) | 1.948495383610839 TFLOPS | UNVERIFIED | UNVERIFIED | current | [`profiles/cpu.json`](../profiles/cpu.json) | CPU profile cell. Claimed TFLOPS is unpublished, so UNVERIFIED. |
| FP64 library GEMM (CPU profile) | null | 0.8630053120506092 TFLOPS | UNVERIFIED | UNVERIFIED | current | [`profiles/cpu.json`](../profiles/cpu.json) | CPU profile cell. Claimed TFLOPS is unpublished, so UNVERIFIED. |

Boundary fields for measured cells:

- `lib_fp32`: device=AMD Ryzen 9 9900X3D; driver=None; rocm=None; clang=None; shape=2048^3; date=2026-12-17; source=profiles/cpu.json
- `lib_fp64`: device=AMD Ryzen 9 9900X3D; driver=None; rocm=None; clang=None; shape=2048^3; date=2026-12-17; source=profiles/cpu.json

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

## Trust / signed results

Fed from Phase 10 signed submission bundles (`anychip export --sign`, `anychip import`). Each imported bundle carries an environment hash and a result hash signed with Ed25519. Tampered bundles fail verification and are not treated as measurements. Existing measured cells on this card are unchanged. Fixture imports stay off the default card.

| Bundle | Result hash | Verdict | Note |
|---|---|---|---|
| Imported signed bundles | — | UNVERIFIED | No signed submission imported for this SKU. Run `anychip export --sign` and `anychip import`. |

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
