# System summary

Devices: 4

| Chip | Class | Status | Card |
| --- | --- | --- | --- |
| AMD Ryzen 9 9900X3D | cpu | available | [`cpu-package-0.md`](cpu-package-0.md) |
| AMD Radeon Graphics | igpu | available | [`pci-0000-0c-00.0-1002-fixture-igpu-9900x3d.md`](pci-0000-0c-00.0-1002-fixture-igpu-9900x3d.md) |
| AMD Radeon RX 9070 XT | dgpu | available | [`pci-0000-03-00.0-1002-fixture-rx-9070-xt.md`](pci-0000-03-00.0-1002-fixture-rx-9070-xt.md) |
| AMD Radeon RX 5700 XT | dgpu | available | [`pci-0000-04-00.0-1002-fixture-rx-5700-xt.md`](pci-0000-04-00.0-1002-fixture-rx-5700-xt.md) |

FIXTURE DATA - not a real measurement

## Question coverage

Phase 12 question coverage per format: asked / answered / wall. Asked counts come from the expander. Answered stays 0 and every row stays UNVERIFIED until a live run. Walls are results. When the committed catalog is absent the expander uses fixture question text, never as a measurement.

Catalog source: fixture question text (committed catalog files are absent). Not a measurement.

Asked 497416 / answered 0 / wall 432. Verdict: UNVERIFIED.

| Chip | Class | Formats | Asked | Answered | Wall | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| cpu:package:0 | cpu | 73 | 124492 | 0 | 0 | UNVERIFIED |
| pci:0000:0c:00.0:1002:fixture:igpu-9900x3d | igpu | 73 | 124308 | 0 | 144 | UNVERIFIED |
| pci:0000:03:00.0:1002:fixture:rx-9070-xt | dgpu | 73 | 124308 | 0 | 144 | UNVERIFIED |
| pci:0000:04:00.0:1002:fixture:rx-5700-xt | dgpu | 73 | 124308 | 0 | 144 | UNVERIFIED |

Walls are results.

## Phase 13 dtype-matrix families

Phase 13 dtype-matrix families. Each family crosses the dtype registry after the Phase 12 per-type applicability filter. Every row stays UNVERIFIED until a live run. Fixture harness output is not copied onto this card as a measurement.

### cpu:package:0 (cpu, x86_64)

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


### pci:0000:0c:00.0:1002:fixture:igpu-9900x3d (igpu, gfx1036)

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


### pci:0000:03:00.0:1002:fixture:rx-9070-xt (dgpu, gfx1201)

| Family | Asked types | Answered | Wall | Emulated | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Packed SIMD math (v_pk_*) per dtype | 94 | 0 | 0 | 82 | UNVERIFIED |
| Wave64 vs wave32 for WMMA / SWMMAC | 93 | 0 | 0 | 81 | UNVERIFIED |
| Denormal and flush-to-zero mode bits per format and lane | 54 | 0 | 0 | 47 | UNVERIFIED |
| Scale-factor storage dtype: FP32 vs BF16 vs E8M0 | 69 | 0 | 0 | 57 | UNVERIFIED |
| Asymmetric zero-point integer quantization | 37 | 0 | 0 | 32 | UNVERIFIED |
| Conversion throughput for every format pair | 95 | 0 | 0 | 83 | UNVERIFIED |
| LDS bank conflicts by element width | 94 | 0 | 0 | 0 | UNVERIFIED |
| Grouped GEMM for MoE experts, per format | 93 | 0 | 0 | 81 | UNVERIFIED |
| Launch overhead vs kernel time at decode shapes | 94 | 0 | 0 | 82 | UNVERIFIED |
| Reduction-order sensitivity per accumulator dtype | 94 | 0 | 0 | 82 | UNVERIFIED |
| Atomic throughput and determinism per dtype | 94 | 0 | 0 | 82 | UNVERIFIED |
| Shuffle / DPP reductions per dtype | 94 | 0 | 0 | 82 | UNVERIFIED |
| Cache hints (GLC / SLC / nontemporal) x format | 95 | 0 | 0 | 0 | UNVERIFIED |
| KV-cache dtype with K and V tested separately | 94 | 0 | 0 | 82 | UNVERIFIED |
| Rounding-mode matrix per conversion path | 53 | 0 | 0 | 46 | UNVERIFIED |
| Signed x unsigned dot-product mixes | 36 | 0 | 0 | 31 | UNVERIFIED |
| Perf per watt per format at fixed clocks | 93 | 0 | 0 | 81 | UNVERIFIED |
| Host-to-device transfer rate by stored dtype | 95 | 0 | 0 | 0 | UNVERIFIED |
| FMA contraction / fast-math effects per format | 35 | 0 | 0 | 28 | UNVERIFIED |
| 2:4 sparsity metadata patterns x dtype | 93 | 0 | 0 | 81 | UNVERIFIED |
| Output-dtype matrix | 81 | 0 | 0 | 69 | UNVERIFIED |
| Quantized embedding / gather paths | 42 | 0 | 0 | 33 | UNVERIFIED |
| Cost of switching between formats on one GPU | 95 | 0 | 0 | 0 | UNVERIFIED |
| Batch invariance | 93 | 0 | 0 | 81 | UNVERIFIED |
| Data-dependent timing probe | 94 | 0 | 0 | 82 | UNVERIFIED |
| Strix Halo bandwidth-capped roofline model | 93 | 0 | 0 | 0 | UNVERIFIED |

Strix Halo live data: UNVERIFIED until the box exists. The bandwidth-capped model is present; no live numbers are recorded.


### pci:0000:04:00.0:1002:fixture:rx-5700-xt (dgpu, gfx1010)

| Family | Asked types | Answered | Wall | Emulated | Verdict |
| --- | ---: | ---: | ---: | ---: | --- |
| Packed SIMD math (v_pk_*) per dtype | 94 | 0 | 0 | 87 | UNVERIFIED |
| Wave64 vs wave32 for WMMA / SWMMAC | 93 | 0 | 93 | 0 | UNVERIFIED |
| Denormal and flush-to-zero mode bits per format and lane | 54 | 0 | 0 | 51 | UNVERIFIED |
| Scale-factor storage dtype: FP32 vs BF16 vs E8M0 | 69 | 0 | 0 | 62 | UNVERIFIED |
| Asymmetric zero-point integer quantization | 37 | 0 | 0 | 33 | UNVERIFIED |
| Conversion throughput for every format pair | 95 | 0 | 0 | 88 | UNVERIFIED |
| LDS bank conflicts by element width | 94 | 0 | 0 | 7 | UNVERIFIED |
| Grouped GEMM for MoE experts, per format | 93 | 0 | 0 | 86 | UNVERIFIED |
| Launch overhead vs kernel time at decode shapes | 94 | 0 | 0 | 87 | UNVERIFIED |
| Reduction-order sensitivity per accumulator dtype | 94 | 0 | 0 | 87 | UNVERIFIED |
| Atomic throughput and determinism per dtype | 94 | 0 | 0 | 88 | UNVERIFIED |
| Shuffle / DPP reductions per dtype | 94 | 0 | 0 | 87 | UNVERIFIED |
| Cache hints (GLC / SLC / nontemporal) x format | 95 | 0 | 0 | 7 | UNVERIFIED |
| KV-cache dtype with K and V tested separately | 94 | 0 | 0 | 87 | UNVERIFIED |
| Rounding-mode matrix per conversion path | 53 | 0 | 0 | 50 | UNVERIFIED |
| Signed x unsigned dot-product mixes | 36 | 0 | 0 | 32 | UNVERIFIED |
| Perf per watt per format at fixed clocks | 93 | 0 | 0 | 86 | UNVERIFIED |
| Host-to-device transfer rate by stored dtype | 95 | 0 | 0 | 7 | UNVERIFIED |
| FMA contraction / fast-math effects per format | 35 | 0 | 0 | 32 | UNVERIFIED |
| 2:4 sparsity metadata patterns x dtype | 93 | 0 | 93 | 0 | UNVERIFIED |
| Output-dtype matrix | 81 | 0 | 0 | 74 | UNVERIFIED |
| Quantized embedding / gather paths | 42 | 0 | 0 | 36 | UNVERIFIED |
| Cost of switching between formats on one GPU | 95 | 0 | 0 | 7 | UNVERIFIED |
| Batch invariance | 93 | 0 | 0 | 86 | UNVERIFIED |
| Data-dependent timing probe | 94 | 0 | 0 | 87 | UNVERIFIED |
| Strix Halo bandwidth-capped roofline model | 93 | 0 | 0 | 7 | UNVERIFIED |

Strix Halo live data: UNVERIFIED until the box exists. The bandwidth-capped model is present; no live numbers are recorded.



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
