# System summary

Devices: 4

| Chip | Class | Status | Card |
| --- | --- | --- | --- |
| AMD Ryzen 9 9900X3D | cpu | available | [`cpu-package-0.md`](cpu-package-0.md) |
| AMD Radeon Graphics | igpu | available | [`pci-0000-0c-00.0-1002-fixture-igpu-9900x3d.md`](pci-0000-0c-00.0-1002-fixture-igpu-9900x3d.md) |
| AMD Radeon RX 9070 XT | dgpu | available | [`pci-0000-03-00.0-1002-fixture-rx-9070-xt.md`](pci-0000-03-00.0-1002-fixture-rx-9070-xt.md) |
| AMD Radeon RX 5700 XT | dgpu | available | [`pci-0000-04-00.0-1002-fixture-rx-5700-xt.md`](pci-0000-04-00.0-1002-fixture-rx-5700-xt.md) |

FIXTURE DATA - not a real measurement

counting_basis: tops_v1: instr/s x dense-equivalent MACs x 2

Compute headlines from committed records:

| Chip | Row | Measured | Verdict |
| --- | --- | --- | --- |
| AMD Radeon RX 9070 XT | INT4 WMMA dense (`__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12`) | 482.5 TOPS | 72.6% of clock-scaled peak |
| AMD Radeon RX 9070 XT | INT8 WMMA dense (IU8) | 240.3 TOPS | 72.4% of clock-scaled peak |
| AMD Radeon RX 9070 XT | FP16 WMMA dense F32-acc (issue-rate) | 108.5 TFLOPS | 65.7% of clock-scaled peak |
| AMD Radeon RX 9070 XT | FP16 WMMA dense F16-acc (issue-rate) | 104.5 TFLOPS | 63.3% of clock-scaled peak |
| AMD Radeon RX 9070 XT | INT4 SWMMAC K=64 (effective, 2:4 sparse) | 905.4 TOPS | 68.6% of clock-scaled peak |
| AMD Radeon RX 9070 XT | INT8 SWMMAC (effective, 2:4 sparse) | 462.6 TOPS | 70.1% of clock-scaled peak |
| AMD Radeon RX 9070 XT | FP16 SWMMAC (effective, 2:4 sparse) | 213.7 TOPS | 64.8% of clock-scaled peak |
| AMD Radeon RX 9070 XT | FP8 SWMMAC fp8_fp8 (effective, 2:4 sparse) | 382.6 TOPS | 58.0% of clock-scaled peak |
| AMD Radeon RX 9070 XT | FP8 SWMMAC fp8_bf8 (effective, 2:4 sparse) | 380.6 TOPS | 57.7% of clock-scaled peak |
| AMD Radeon RX 9070 XT | FP8 SWMMAC bf8_fp8 (effective, 2:4 sparse) | 381.5 TOPS | 57.8% of clock-scaled peak |
| AMD Radeon RX 9070 XT | FP8 SWMMAC bf8_bf8 (effective, 2:4 sparse) | 381.8 TOPS | 57.9% of clock-scaled peak |
| AMD Radeon RX 9070 XT | INT4 SWMMAC K=64 secondary (960x1) | 759.9 TOPS | 57.6% of clock-scaled peak |
| AMD Radeon RX 9070 XT | INT8 SWMMAC secondary (960x1) | 371.9 TOPS | 56.4% of clock-scaled peak |
| AMD Radeon RX 9070 XT | FP16 SWMMAC secondary (960x1) | 170.5 TOPS | 51.7% of clock-scaled peak |
| AMD Radeon RX 9070 XT | FP8 SWMMAC fp8_fp8 secondary (960x1) | 336.6 TOPS | 51.0% of clock-scaled peak |
BLOCKED is not a status.
