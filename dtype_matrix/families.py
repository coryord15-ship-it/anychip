"""Phase 13 family catalog: 23 dtype-matrix families plus extra probes."""
from __future__ import annotations

FAMILIES = (
    "packed_simd_math",
    "wave_wmma_swmmac",
    "denormal_ftz",
    "scale_factor_storage",
    "asymmetric_zero_point",
    "conversion_throughput",
    "lds_bank_conflicts",
    "grouped_gemm_moe",
    "launch_overhead_decode",
    "reduction_order",
    "atomic_throughput",
    "shuffle_dpp_reductions",
    "cache_hints",
    "kv_cache_dtype",
    "rounding_mode_matrix",
    "signed_unsigned_dot",
    "perf_per_watt",
    "h2d_transfer_rate",
    "fma_contraction",
    "sparsity_2_4_metadata",
    "output_dtype_matrix",
    "quantized_embedding_gather",
    "format_switch_cost",
    "batch_invariance",
    "data_dependent_timing",
    "strix_halo_roofline",
)

FAMILY_TITLES = {
    "packed_simd_math": "Packed SIMD math (v_pk_*) per dtype",
    "wave_wmma_swmmac": "Wave64 vs wave32 for WMMA / SWMMAC",
    "denormal_ftz": "Denormal and flush-to-zero mode bits per format and lane",
    "scale_factor_storage": "Scale-factor storage dtype: FP32 vs BF16 vs E8M0",
    "asymmetric_zero_point": "Asymmetric zero-point integer quantization",
    "conversion_throughput": "Conversion throughput for every format pair",
    "lds_bank_conflicts": "LDS bank conflicts by element width",
    "grouped_gemm_moe": "Grouped GEMM for MoE experts, per format",
    "launch_overhead_decode": "Launch overhead vs kernel time at decode shapes",
    "reduction_order": "Reduction-order sensitivity per accumulator dtype",
    "atomic_throughput": "Atomic throughput and determinism per dtype",
    "shuffle_dpp_reductions": "Shuffle / DPP reductions per dtype",
    "cache_hints": "Cache hints (GLC / SLC / nontemporal) x format",
    "kv_cache_dtype": "KV-cache dtype with K and V tested separately",
    "rounding_mode_matrix": "Rounding-mode matrix per conversion path",
    "signed_unsigned_dot": "Signed x unsigned dot-product mixes",
    "perf_per_watt": "Perf per watt per format at fixed clocks",
    "h2d_transfer_rate": "Host-to-device transfer rate by stored dtype",
    "fma_contraction": "FMA contraction / fast-math effects per format",
    "sparsity_2_4_metadata": "2:4 sparsity metadata patterns x dtype",
    "output_dtype_matrix": "Output-dtype matrix",
    "quantized_embedding_gather": "Quantized embedding / gather paths",
    "format_switch_cost": "Cost of switching between formats on one GPU",
    "batch_invariance": "Batch invariance",
    "data_dependent_timing": "Data-dependent timing probe",
    "strix_halo_roofline": "Strix Halo bandwidth-capped roofline model",
}

# Extra probes requested alongside the 23 families.
EXTRA_FAMILIES = (
    "batch_invariance",
    "data_dependent_timing",
    "strix_halo_roofline",
)

MATRIX_FAMILIES = tuple(f for f in FAMILIES if f not in EXTRA_FAMILIES)

# Dry-run timing table: fake seconds, not measurements.
FAKE_FAMILY_BASE_S = {name: 0.003 for name in FAMILIES}
FAKE_FAMILY_BASE_S["strix_halo_roofline"] = 0.001
FAKE_FAMILY_BASE_S["conversion_throughput"] = 0.004
FAKE_FAMILY_BASE_S["wave_wmma_swmmac"] = 0.005

DEEP_FAMILIES = frozenset({
    "conversion_throughput",
    "rounding_mode_matrix",
    "grouped_gemm_moe",
    "sparsity_2_4_metadata",
})

KV_LAYOUTS = ("K", "V")
WAVE_LAYOUTS = ("wave32", "wave64")
SCALE_LAYOUTS = ("fp32", "bf16", "e8m0")
CACHE_LAYOUTS = ("glc", "slc", "nontemporal")
ROUND_LAYOUTS = ("rne", "rtz", "rup", "rdn")
