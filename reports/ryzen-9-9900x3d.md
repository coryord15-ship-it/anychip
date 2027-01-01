# Silicon report card — AMD Ryzen 9 9900X3D

- Device query: `9900x3d`
- Arch: `zen5`
- Spec file: `specs/ryzen-9-9900x3d.json`
- Profile: `profiles/cpu.json`
- Generated: 2027-01-01

## Tolerance rule

MATCH if |measured-claimed|/|claimed| <= 0.05; BEATS if measured > claimed*1.05; MISSES if measured < claimed*0.95; UNVERIFIED if claimed or measured or evidence is missing, units/kinds cannot be compared, or a hold note applies. Exact identity rows MATCH on equality. Missing data is UNVERIFIED.

Claimed values come only from `specs/` records with a URL and a claims string. A missing measurement is UNVERIFIED, never a guess.

Adapter listing (fixture):
- rocm: AMD Radeon RX 9070 XT gfx1201
- rocm: AMD Radeon RX 5700 XT gfx1010
- vulkan: AMD Radeon RX 9070 XT gfx1201
- vulkan: AMD Radeon RX 5700 XT gfx1010
- cpu: AMD Ryzen 9 9900X3D x86_64

## Compute per format

| Row | Claimed | Measured | Verdict | Evidence | Note |
|---|---|---|---|---|---|
| CPU cores | 12 cores | — | UNVERIFIED | — | upstream.lock.json records the host CPU name 'AMD Ryzen 9 9900X3D' and does not store a measured core count. Left UNVERIFIED. |
| FP32 library GEMM (CPU profile) | null (AMD's Ryzen 9 9900X3D product page does not publish a peak FP32 TFLOPS figure.) | 1.948495383610839 TFLOPS | UNVERIFIED | [`profiles/cpu.json`](../profiles/cpu.json) | CPU profile cell. Claimed TFLOPS is unpublished, so UNVERIFIED. |
| FP64 library GEMM (CPU profile) | null | 0.8630053120506092 TFLOPS | UNVERIFIED | [`profiles/cpu.json`](../profiles/cpu.json) | CPU profile cell. Claimed TFLOPS is unpublished, so UNVERIFIED. |

Boundary fields for measured cells:

- `lib_fp32`: device=AMD Ryzen 9 9900X3D; driver=None; rocm=None; clang=None; shape=2048^3; date=2026-12-17; source=profiles/cpu.json
- `lib_fp64`: device=AMD Ryzen 9 9900X3D; driver=None; rocm=None; clang=None; shape=2048^3; date=2026-12-17; source=profiles/cpu.json

## Memory hierarchy

| Row | Claimed | Measured | Verdict | Evidence | Note |
|---|---|---|---|---|---|
| System memory bandwidth | null (AMD's product page lists dual-channel DDR5 and Max Memory Speed 2x1R/2x2R DDR5-5600. It does not publish a GB/s bandwidth number. 89.6 GB/s is a third-party derivation and is not entered as a claimed value.) | — | UNVERIFIED | — | Claimed GB/s unpublished; no in-repo STREAM measurement. |
| L1 cache | 960 KB | — | UNVERIFIED | — | No measured cache-size probe in the repo record. |
| L2 cache | 12 MB | — | UNVERIFIED | — | No measured cache-size probe in the repo record. |
| L3 cache | 128 MB | — | UNVERIFIED | — | No measured cache-size probe in the repo record. |

## Clocks / boost

| Row | Claimed | Measured | Verdict | Evidence | Note |
|---|---|---|---|---|---|
| Max boost clock | 5500 MHz | — | UNVERIFIED | — | No in-repo sustained CPU clock measurement. |

## Power / efficiency

| Row | Claimed | Measured | Verdict | Evidence | Note |
|---|---|---|---|---|---|
| Default TDP | 120 W | — | UNVERIFIED | — | No in-repo package-power measurement. |

## Graphics / media

Placeholder section: claimed codec rows are listed; measured codec support is filled by later phases.

| Row | Claimed | Measured | Verdict | Evidence | Note |
|---|---|---|---|---|---|
| iGPU graphics frequency | 2200 MHz | 2200.0 MHz | MATCH | [`power_state_hold_grades.json`](../power_state_hold_grades.json) | iGPU sustained core clock from power_state_hold_grades.json. Media codec measurement remains a later-phase placeholder. |
| H.264 decode | null (AMD's Ryzen 9 9900X3D product page does not list media codec support.) | — | UNVERIFIED | — | Placeholder: media measurement is filled by later phases. |
| AV1 decode | null (AMD's Ryzen 9 9900X3D product page does not list media codec support.) | — | UNVERIFIED | — | Placeholder: media measurement is filled by later phases. |

Boundary fields for measured cells:

- `igpu_clock`: device=AMD Radeon(TM) Graphics (iGPU); driver=None; rocm=None; clang=None; shape=None; date=2026-12-26; source=power_state_hold_grades.json

## Exposure gaps

Placeholder for Phase 3, with seed rows from the current substrate and library-exposure record.

| Row | Claimed | Measured | Verdict | Evidence | Note |
|---|---|---|---|---|---|
| Phase 3 exposure-gap census | null | — | UNVERIFIED | — | Placeholder for Phase 3. |
