# Environment inventory — gfx1201 unit pci:0000:03:00.0:1002:744c

- **id:** gfx1201-fresh-run-environment-inventory-2027-01-01
- **date:** 2027-01-01
- **device:** gfx1201 (RX 9070 XT), card1, PCI 0000:03:00.0, hwmon7
- **unit_id:** pci:0000:03:00.0:1002:744c
- **measurement_class:** live
- **settings_id:** owner-rig-rocm-7.2.4
- **source:** first-timer AnyChip run, PC recon step (inventory-first),
  recorded in FRESH-RUN-LOG.md (committed beside this record), W3 section
- **sclk_stamp:** not applicable — environment inventory; no throughput
  or clock measurement was taken
- **counting_basis:** not applicable — no throughput record

## What was on the box (measured 2027-01-01, before any install)

| Component | State |
|---|---|
| ROCm | 7.2.4 (present) |
| hipBLASLt | system install (present) |
| MIOpen | present |
| cmake | present |
| git | 2.43 |
| Python | 3.12.3 |
| glslang | 15.1.0 |
| SPIRV-Tools | v2025.1 |
| aiter | **ABSENT** |

## What this record evidences

- The shader toolchain on the box is the older one (glslang 15.1.0 /
  SPIRV-Tools v2025.1), so the native-FP8 Vulkan compiler wall recorded
  in battery session 2 stands; the dependency manifest should pin
  SPIRV-Tools against this record.
- aiter is the only gap in the ROCm-side library set the suite
  expects; everything else the manifest lists was already present.
