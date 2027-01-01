"""ISA capability facts for gfx1201 and gfx1010.

These are architecture features, not measurements. A missing native
function gets an emulation path plus a fix-pack stub. A feature the
ISA does not have is a recorded wall.
"""
from __future__ import annotations

ISA_FEATURES = {
    "gfx1201": {
        "name": "RX 9070 XT",
        "wave32": True,
        "wave64": True,
        "packed_simd": True,
        "wmma": True,
        "swmmac": True,
        "fp8": True,
        "sparsity_2_4": True,
        "dpp": True,
        "lds": True,
        "glc_slc_nontemporal": True,
        "denorm_ftz": True,
        "atomics_fp32": True,
        "atomics_fp64": True,
    },
    "gfx1010": {
        "name": "RX 5700 XT",
        "wave32": True,
        "wave64": True,
        "packed_simd": True,
        "wmma": False,
        "swmmac": False,
        "fp8": False,
        "sparsity_2_4": False,
        "dpp": True,
        "lds": True,
        "glc_slc_nontemporal": True,
        "denorm_ftz": True,
        "atomics_fp32": True,
        "atomics_fp64": False,
    },
}

# Native dtype coverage on each ISA. Absence of a native function is
# not an ISA wall: the standing rule requires emulation + a fix-pack stub.
NATIVE_DTYPES = {
    "gfx1201": frozenset({
        "fp16", "bf16", "fp32", "fp64", "tf32", "int8", "uint8", "int4",
        "int16", "int32", "fp8_e4m3", "fp8_e5m2",
    }),
    "gfx1010": frozenset({
        "fp16", "fp32", "fp64", "int8", "uint8", "int16", "int32",
    }),
}

FP8_DTYPES = frozenset({
    "fp8_e4m3", "fp8_e5m2", "fp8_e4m3_fnuz", "fp8_e5m2_fnuz",
    "fp8_e3m4", "hif8", "mxfp8",
})

FIXPACK_STUBS = {
    ("gfx1010", "packed_simd_math"): "upstream-drafts/fixpacks/phase13-gfx1010-packed-emul",
    ("gfx1010", "fp8"): "upstream-drafts/fixpacks/phase13-gfx1010-fp8-emul",
    ("gfx1201", "packed_simd_math"): "upstream-drafts/fixpacks/phase13-gfx1201-packed-exotic",
    ("gfx1201", "wave_wmma_swmmac"): "upstream-drafts/fixpacks/phase13-gfx1201-wmma-unexposed",
    ("gfx1010", "wave_wmma_swmmac"): "upstream-drafts/fixpacks/phase13-gfx1010-wmma-emul",
}


def isa_features(arch):
    return dict(ISA_FEATURES.get(arch) or {})


def native_dtype(arch, fmt):
    return fmt in (NATIVE_DTYPES.get(arch) or ())


def family_isa_decision(arch, family, fmt):
    """Return run_path, wall_reason, fixpack, emulation note.

    ISA-absent features are walls. Missing native functions are
    emulated and carry a DRAFT fix-pack stub path.
    """
    feats = ISA_FEATURES.get(arch)
    if not feats:
        return {
            "run_path": "emulated",
            "wall_reason": None,
            "fixpack": None,
            "note": f"unknown arch {arch}; emulation floor",
            "isa_wall": False,
        }

    if family == "wave_wmma_swmmac":
        if not feats["wmma"] and not feats["swmmac"]:
            return {
                "run_path": None,
                "wall_reason": (
                    f"wall: {arch} ISA has no WMMA and no SWMMAC; "
                    f"wave32/wave64 matrix probe cannot issue those ops"
                ),
                "fixpack": FIXPACK_STUBS.get((arch, family)),
                "note": "ISA wall recorded; emulation stub kept for bring-up",
                "isa_wall": True,
            }
        if not native_dtype(arch, fmt) and fmt not in ("fp16", "bf16", "int8"):
            return {
                "run_path": "emulated",
                "wall_reason": None,
                "fixpack": FIXPACK_STUBS.get((arch, family)),
                "note": f"no native WMMA dtype {fmt} on {arch}; emulation path",
                "isa_wall": False,
            }
        return {
            "run_path": "native" if native_dtype(arch, fmt) else "built",
            "wall_reason": None,
            "fixpack": None,
            "note": None,
            "isa_wall": False,
        }

    if family == "sparsity_2_4_metadata" and not feats["sparsity_2_4"]:
        return {
            "run_path": None,
            "wall_reason": (
                f"wall: {arch} ISA has no 2:4 structured-sparsity metadata path"
            ),
            "fixpack": None,
            "note": "ISA wall",
            "isa_wall": True,
        }

    if fmt in FP8_DTYPES and not feats["fp8"]:
        return {
            "run_path": "emulated",
            "wall_reason": None,
            "fixpack": FIXPACK_STUBS.get((arch, "fp8")),
            "note": (
                f"{arch} has no native FP8 function for {fmt}; "
                f"emulation path plus fix-pack stub"
            ),
            "isa_wall": False,
        }

    if family == "packed_simd_math" and not native_dtype(arch, fmt):
        return {
            "run_path": "emulated",
            "wall_reason": None,
            "fixpack": FIXPACK_STUBS.get((arch, family)),
            "note": (
                f"no native packed SIMD function for {fmt} on {arch}; "
                f"emulation path plus fix-pack stub"
            ),
            "isa_wall": False,
        }

    if family == "atomic_throughput" and fmt == "fp64" and not feats["atomics_fp64"]:
        return {
            "run_path": "emulated",
            "wall_reason": None,
            "fixpack": None,
            "note": f"{arch} has no native FP64 atomic; emulation path",
            "isa_wall": False,
        }

    if not native_dtype(arch, fmt) and family not in (
            "h2d_transfer_rate", "cache_hints", "format_switch_cost",
            "strix_halo_roofline", "lds_bank_conflicts"):
        return {
            "run_path": "emulated",
            "wall_reason": None,
            "fixpack": FIXPACK_STUBS.get((arch, family)),
            "note": f"no native function for {fmt} on {arch}; emulation path",
            "isa_wall": False,
        }

    return {
        "run_path": "native" if native_dtype(arch, fmt) else "built",
        "wall_reason": None,
        "fixpack": None,
        "note": None,
        "isa_wall": False,
    }
