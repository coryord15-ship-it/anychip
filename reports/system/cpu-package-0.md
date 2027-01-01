# Device card: AMD Ryzen 9 9900X3D

- stable_id: `cpu:package:0`
- class: cpu
- status: available
- vendor: amd
- arch/ISA: x86_64
- PCI: None
- DRM: None / None
- hwmon: None
- HIP index: None
- Vulkan index: None
- memory: None
- driver: kernel
- adapters: cpu
- aliases: cpu, cpu0, x86_64, cpu:package:0
- counting_basis: tops_v1: instr/s x dense-equivalent MACs x 2
- sclk_stamp: None
- family: cpu
- shader engines x arrays x CUs: None x None x None (enabled CUs None; source driver, never name)

Classification evidence (name strings are not used):
- cpu package/CCD identity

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




BLOCKED is not a status.
