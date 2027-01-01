"""Per-family applicability using the Phase 12 per-type filter.

Walks every dtype-registry type. A family only receives a cell when
the type's kind, domain, and anatomy make the probe meaningful.
"""
from __future__ import annotations

import dtype_registry
from questions.rules import format_profile, is_gemm_type

from dtype_matrix.families import FAMILIES

NON_OPERAND_KINDS = frozenset({
    "power-behavior", "axis", "cooperation", "boolean-matrix",
})
FLOAT_KINDS = frozenset({
    "float", "float-stochastic", "split-float", "accumulation-view",
    "posit", "logarithmic", "complex", "block-float",
})
INT_KINDS = frozenset({
    "int", "int-saturating", "int-modular", "ternary", "fixed-point",
})
QUANT_KINDS = frozenset({"method", "block-scaled", "role"})
STORED_SKIP = frozenset({"power-behavior", "axis", "cooperation"})

# WMMA / SWMMAC operand set on RDNA4. Other types still get a cell
# when they are GEMM operands: the harness records emulation or a wall.
WMMA_NATIVE_HINTS = frozenset({
    "fp16", "bf16", "fp8_e4m3", "fp8_e5m2", "int8", "uint8", "int4",
    "fp8_e4m3_fnuz", "fp8_e5m2_fnuz",
})


def _profile(entry):
    profile = format_profile(entry)
    profile["entry"] = entry
    profile["gemm_filter"] = is_gemm_type(entry)
    return profile


def _numeric(profile):
    kind = profile["kind"]
    if kind in NON_OPERAND_KINDS:
        return False
    return bool(
        profile["gemm"] or profile["method"] or kind in ("role",)
        or profile["float_like"] or profile["int_like"]
        or profile["block_scaled"]
    )


def _stored(profile):
    return profile["kind"] not in STORED_SKIP


def family_applies(family, entry):
    """Return (mode, note) or (None, reason) when the family skips the type."""
    profile = _profile(entry)
    name = profile["name"]
    kind = profile["kind"]
    bits = profile.get("bits")

    if family not in FAMILIES:
        return None, f"unknown family {family}"

    if family == "packed_simd_math":
        if kind in NON_OPERAND_KINDS:
            return None, f"{name} ({kind}) is not a packed SIMD operand"
        if profile["method"]:
            return "adapt", f"packed SIMD adapted to quant method {name}"
        if not _numeric(profile):
            return None, f"packed SIMD does not apply to {name}"
        if bits is not None and bits > 64 and kind not in ("composite", "accumulator"):
            return "adapt", f"{name} packed as component lanes, not a native pack"
        return "as-is" if name in ("fp16", "fp32", "int16", "int32") else "adapt", None

    if family == "wave_wmma_swmmac":
        if not profile["gemm_filter"] and not profile["method"]:
            return None, (
                f"{name} is not a GEMM operand; Phase 12 filter drops "
                f"WMMA/SWMMAC cells"
            )
        if profile["method"]:
            return "adapt", f"WMMA/SWMMAC adapted to method {name} storage"
        if name in WMMA_NATIVE_HINTS:
            return "as-is", None
        return "adapt", f"WMMA/SWMMAC rewritten for {name}; native tile may be absent"

    if family == "denormal_ftz":
        if profile["float_like"] or kind in ("complex", "block-scaled", "block-float"):
            return "as-is" if profile["float_like"] else "adapt", None
        if profile["method"]:
            return "adapt", f"denormal/FTZ adapted to method {name} decode path"
        return None, f"denormal/FTZ needs a floating format; {name} is {kind}"

    if family == "scale_factor_storage":
        if profile["block_scaled"] or profile["method"] or kind == "role":
            return "as-is" if profile["block_scaled"] else "adapt", None
        if name in ("fp32", "bf16", "fp16", "fp8_e4m3", "mxfp8", "nvfp4"):
            return "adapt", f"scale-factor storage probed against payload {name}"
        if profile["int_like"] or profile["float_like"]:
            return "adapt", f"scale-factor storage rewritten for {name}"
        return None, f"scale-factor storage does not apply to {name}"

    if family == "asymmetric_zero_point":
        if profile["int_like"] or profile["method"] or kind in ("role", "block-scaled"):
            return "as-is" if profile["int_like"] else "adapt", None
        return None, f"asymmetric zero-point needs an integer/quant type; {name} is {kind}"

    if family == "conversion_throughput":
        if not _stored(profile):
            return None, f"{name} ({kind}) has no stored conversion path"
        return "as-is" if profile["gemm_filter"] else "adapt", None

    if family == "lds_bank_conflicts":
        if kind in NON_OPERAND_KINDS:
            return None, f"{name} ({kind}) is not an LDS element type"
        if bits is None:
            return "adapt", f"{name} LDS width taken from anatomy"
        return "as-is", None

    if family == "grouped_gemm_moe":
        if not profile["gemm_filter"] and not profile["method"]:
            return None, f"Phase 12 GEMM filter drops grouped GEMM for {name}"
        return "as-is" if profile["gemm_filter"] else "adapt", None

    if family == "launch_overhead_decode":
        if not profile["gemm_filter"] and not profile["method"] and kind != "role":
            return None, f"decode launch probe skips non-operand {name}"
        return "as-is" if profile["gemm_filter"] else "adapt", None

    if family == "reduction_order":
        if kind in NON_OPERAND_KINDS or profile["method"]:
            if profile["method"]:
                return "adapt", f"reduction-order adapted after {name} dequant"
            return None, f"reduction-order skips {name} ({kind})"
        if not _numeric(profile):
            return None, f"reduction-order does not apply to {name}"
        return "as-is", None

    if family == "atomic_throughput":
        if kind in NON_OPERAND_KINDS:
            return None, f"atomics skip {name} ({kind})"
        if bits in (32, 64) or name in ("fp32", "fp64", "int32", "uint32", "int64", "uint64"):
            return "as-is", None
        if _numeric(profile) or profile["method"]:
            return "adapt", f"atomics on {name} via packed/emulated 32-bit words"
        return None, f"atomics do not apply to {name}"

    if family == "shuffle_dpp_reductions":
        if kind in NON_OPERAND_KINDS:
            return None, f"shuffle/DPP skips {name} ({kind})"
        if not _numeric(profile) and not profile["method"]:
            return None, f"shuffle/DPP does not apply to {name}"
        return "as-is" if profile["gemm_filter"] else "adapt", None

    if family == "cache_hints":
        if not _stored(profile):
            return None, f"cache hints skip {name} ({kind})"
        return "as-is" if bits else "adapt", None

    if family == "kv_cache_dtype":
        if kind in NON_OPERAND_KINDS:
            return None, f"KV-cache skips {name} ({kind})"
        if kind == "role" or profile["method"] or profile["gemm_filter"] or profile["block_scaled"]:
            return "as-is" if name in ("fp16", "bf16", "fp8_e4m3", "int8") or kind == "role" else "adapt", None
        return None, f"KV-cache does not apply to {name}"

    if family == "rounding_mode_matrix":
        if profile["float_like"] or kind in ("complex", "block-scaled", "split-float"):
            return "as-is" if profile["float_like"] else "adapt", None
        if profile["method"]:
            return "adapt", f"rounding-mode adapted to {name} dequant/convert"
        return None, f"rounding-mode needs a conversion with rounding; {name} is {kind}"

    if family == "signed_unsigned_dot":
        if profile["int_like"] or name in ("int4", "int8", "uint8", "mxint8"):
            return "as-is", None
        if profile["method"] or kind == "block-scaled":
            return "adapt", f"signed/unsigned dot adapted to {name} integer payload"
        return None, f"signed x unsigned dot needs an integer type; {name} is {kind}"

    if family == "perf_per_watt":
        if not profile["gemm_filter"] and not profile["method"]:
            return None, f"Phase 12 GEMM filter drops perf-per-watt for {name}"
        return "as-is" if profile["gemm_filter"] else "adapt", None

    if family == "h2d_transfer_rate":
        if not _stored(profile):
            return None, f"H2D transfer skips {name} ({kind})"
        return "as-is", None

    if family == "fma_contraction":
        if profile["float_like"] or kind in ("complex", "split-float", "accumulation-view"):
            return "as-is" if profile["float_like"] else "adapt", None
        return None, f"FMA contraction needs a floating format; {name} is {kind}"

    if family == "sparsity_2_4_metadata":
        if not profile["gemm_filter"] and kind != "sparsity":
            if profile["method"]:
                return "adapt", f"2:4 metadata adapted to method {name} weights"
            return None, f"Phase 12 GEMM filter drops 2:4 sparsity for {name}"
        return "as-is" if kind == "sparsity" or profile["gemm_filter"] else "adapt", None

    if family == "output_dtype_matrix":
        if not profile["gemm_filter"]:
            return None, f"Phase 12 GEMM filter drops output-dtype cells for {name}"
        return "as-is", None

    if family == "quantized_embedding_gather":
        if profile["method"] or profile["int_like"] or profile["block_scaled"] or kind == "role":
            return "as-is" if profile["method"] or profile["int_like"] else "adapt", None
        if name in ("fp16", "bf16", "fp32", "fp8_e4m3"):
            return "adapt", f"gather baseline on unquantized {name}"
        return None, f"quantized embedding/gather does not apply to {name}"

    if family == "format_switch_cost":
        if not _stored(profile):
            return None, f"format-switch cost skips {name} ({kind})"
        return "as-is", None

    if family == "batch_invariance":
        if not profile["gemm_filter"] and not profile["method"]:
            return None, f"batch invariance skips non-operand {name}"
        return "as-is" if profile["gemm_filter"] else "adapt", None

    if family == "data_dependent_timing":
        if kind in NON_OPERAND_KINDS:
            return None, f"data-dependent timing skips {name} ({kind})"
        if not _numeric(profile) and not profile["method"]:
            return None, f"data-dependent timing does not apply to {name}"
        return "as-is" if profile["gemm_filter"] else "adapt", None

    if family == "strix_halo_roofline":
        if not profile["gemm_filter"] and not profile["method"]:
            return None, f"Strix Halo roofline skips non-operand {name}"
        return "adapt", (
            "model only; live Strix Halo data UNVERIFIED until the box exists"
        )

    return None, f"no applicability rule for {family}"


def applicability_map(family, registry=None):
    registry = registry or dtype_registry.load_registry()
    mapping = {}
    notes = {}
    skipped = {}
    for entry in registry["types"]:
        mode, note = family_applies(family, entry)
        if mode:
            mapping[entry["name"]] = mode
            if note:
                notes[entry["name"]] = note
        else:
            skipped[entry["name"]] = note
    return {
        "family": family,
        "n_types": len(registry["types"]),
        "n_applicable": len(mapping),
        "n_skipped": len(skipped),
        "applicability": mapping,
        "notes": notes,
        "skipped": skipped,
    }


def all_applicability(registry=None):
    registry = registry or dtype_registry.load_registry()
    return {family: applicability_map(family, registry) for family in FAMILIES}
