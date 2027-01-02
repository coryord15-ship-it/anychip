#!/usr/bin/env python3
"""Exposure-gap report: silicon vs compiler vs shipping library.

Usage:
  exposure_gaps.py gfx1201
  exposure_gaps.py gfx1201 --json --out reports
  anychip gaps gfx1201

For every instruction family the census records three levels from
in-repo evidence:

  1. silicon / ISA has it
  2. the compiler accepts it (device-pass __has_builtin, or a compile
     that emits the instruction). A host-pass __has_builtin sweep is
     a known false "not exposed" and is never the compiler verdict.
  3. a shipping library exposes it (hipBLASLt, rocBLAS, rocWMMA,
     MIOpen, ...) with header/source evidence and a version.

Left-on-the-table is the raw-path throughput divided by the best
library-path throughput, and only when both numbers exist in the
repo and share measurement kind and unit. Kernel microbenchmarks
are never mixed with library GEMM or workload tok/s. Missing or
incomparable pairs are UNVERIFIED. BLOCKED is not a status.

Nothing here posts upstream. Each row carries an ``upstream`` pointer
into findings-ledger.json when a matching entry exists, plus a
duplicate-search placeholder.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import isa_diff
import substrate_records

ROOT_CANDIDATES = (
    Path(__file__).resolve().parent,
    Path.cwd(),
)

WHY_REL = "campaigns/fp8-2000/WHY-PHASE-LOG.md"
CAMP_REL = "campaigns/fp8-2000/CAMPAIGN-LOG.md"
LEDGER_REL = "findings-ledger.json"
PROFILE_GFX1201 = "chips/amd/gfx1201/profile.json"
PROFILE_GFX1010 = "chips/amd/gfx1010/profile.json"
PROFILE_CPU = "chips/amd/cpu-package-0/profile.json"

KIND_MICROBENCH = "kernel_microbench"
KIND_LIBRARY_GEMM = "library_gemm"
KIND_WORKLOAD = "workload_tok_s"

# Per-arch matrix ISA. CDNA targets can later mark MFMA/SMFMAC present
# without changing the gfx1201 ABSENT verdict.
RDNA4_ISA_DOC = "https://docs.amd.com/v/u/en-US/rdna4-instruction-set-architecture"
RDNA4_ISA_PDF = "https://gpuopen.com/download/rdna4-instruction-set-architecture.pdf"
LLVM_GFX1201_SPEC = "https://rocmdocs.amd.com/en/latest/reference/gpu-specs.html"
ARCH_MATRIX_ISA = {
    "gfx1201": {
        "isa": "RDNA4",
        "llvm_target": "gfx1201",
        "present": (
            "v_wmma", "v_wmma_iu4", "v_wmma_iu8", "v_wmma_f16",
            "v_swmmac", "v_swmmac_iu4", "v_swmmac_iu8",
            "v_swmmac_f16", "v_swmmac_fp8",
        ),
        "absent": ("v_mfma", "v_mmac", "v_smfmac"),
        "sources": (
            {
                "url": RDNA4_ISA_DOC,
                "claims": (
                    "AMD RDNA4 ISA Reference Guide documents V_WMMA and "
                    "V_SWMMAC; V_MFMA, V_SMFMAC, and V_MMAC are not listed"
                ),
            },
            {
                "url": RDNA4_ISA_PDF,
                "claims": (
                    "RDNA4 ISA PDF section 7.12 lists WMMA and SWMMAC "
                    "matrix instructions only"
                ),
            },
            {
                "url": LLVM_GFX1201_SPEC,
                "claims": "Radeon RX 9070 XT LLVM target name gfx1201",
            },
        ),
    },
}

SWMMAC_VARIANTS = (
    "v_swmmac_f32_16x16x32_f16",
    "v_swmmac_f32_16x16x32_bf16",
    "v_swmmac_f16_16x16x32_f16",
    "v_swmmac_bf16_16x16x32_bf16",
    "v_swmmac_i32_16x16x32_iu8",
    "v_swmmac_i32_16x16x32_iu4",
    "v_swmmac_i32_16x16x64_iu4",
    "v_swmmac_f32_16x16x32_fp8_fp8",
    "v_swmmac_f32_16x16x32_fp8_bf8",
    "v_swmmac_f32_16x16x32_bf8_fp8",
    "v_swmmac_f32_16x16x32_bf8_bf8",
)

FAMILY_LABELS = {
    "v_mfma": "MFMA (v_mfma)",
    "v_mmac": "MMAC (v_mmac)",
    "v_wmma": "WMMA dense (v_wmma)",
    "v_wmma_iu4": "INT4 WMMA iu4",
    "v_wmma_iu8": "INT8 WMMA iu8",
    "v_wmma_f16": "FP16 WMMA f16",
    "v_smfmac": "Sparse MFMA (v_smfmac)",
    "v_swmmac": "SWMMAC 2:4 sparse (11 _w32 variants)",
    "v_swmmac_iu4": "INT4 SWMMAC iu4 K=64 (effective, 2:4 sparse)",
    "v_swmmac_iu8": "INT8 SWMMAC iu8 (effective, 2:4 sparse)",
    "v_swmmac_f16": "FP16 SWMMAC f16 (effective, 2:4 sparse)",
    "v_swmmac_fp8": "FP8 SWMMAC fp8_fp8 (effective, 2:4 sparse)",
    "stock_fp16_library": "Stock ROCm gfx1010 FP16 library path",
}

DUPLICATE_QUERIES = {
    "v_wmma_iu4": [
        "INT4 WMMA iu4 gfx1201 library exposure",
        "rocWMMA iu4 instantiation",
        "__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12",
    ],
    "v_swmmac": [
        "SWMMAC 2:4 sparse WMMA gfx1201",
        "rocWMMA swmmac",
        "v_swmmac library exposure",
    ],
    "v_swmmac_iu4": [
        "SWMMAC iu4 gfx1201",
        "2:4 sparse INT4 WMMA library",
    ],
    "v_swmmac_iu8": ["SWMMAC iu8 gfx1201"],
    "v_swmmac_f16": ["SWMMAC f16 gfx1201"],
    "v_swmmac_fp8": ["SWMMAC fp8 gfx1201"],
    "stock_fp16_library": [
        "gfx1010 FP16 Tensile stock ROCm",
        "RX 5700 XT hipBLASLt FP16",
    ],
}


def repo_root():
    from data_files import repo_root as locate_root
    return locate_root()


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def _require_in_text(text, needle, source):
    if needle not in text:
        raise ValueError(f"evidence {source} does not contain {needle!r}")
    return needle


def _boundary(**kwargs):
    rec = {
        "device": kwargs.get("device"),
        "driver": kwargs.get("driver"),
        "rocm": kwargs.get("rocm"),
        "clang": kwargs.get("clang"),
        "shape": kwargs.get("shape"),
        "date": kwargs.get("date"),
        "source_record": kwargs.get("source_record"),
    }
    extra = kwargs.get("extra") or {}
    rec.update(extra)
    return rec


def load_index(root=None):
    root = Path(root) if root else repo_root()
    return _read_json(root / "specs" / "index.json")


def resolve_sku(device, root=None):
    root = Path(root) if root else repo_root()
    index = load_index(root)
    needle = str(device).strip()
    lowered = needle.lower()
    for sku_id, meta in index["skus"].items():
        ids = [sku_id] + list(meta.get("ids") or [])
        if needle in ids or lowered in {i.lower() for i in ids}:
            spec = _read_json(root / "specs" / meta["file"])
            spec["_file"] = f"specs/{meta['file']}"
            spec["_sku_id"] = sku_id
            return spec
    raise KeyError(f"unknown device {device!r}")


def load_ledger(root):
    path = Path(root) / LEDGER_REL
    if not path.is_file():
        return {"entries": []}
    return _read_json(path)


def match_upstream(family, ledger):
    """Return a findings-ledger pointer if an entry names this family."""
    needles = {
        "v_wmma_iu4": ("iu4", "int4 wmma"),
        "v_wmma": ("wmma",),
        "v_swmmac": ("swmmac", "swmma", "2:4 sparse"),
        "v_swmmac_iu4": ("swmmac", "iu4 sparse"),
        "v_swmmac_iu8": ("swmmac",),
        "v_swmmac_f16": ("swmmac",),
        "v_swmmac_fp8": ("swmmac",),
        "stock_fp16_library": (
            "gfx1010 fp16", "5700 xt fp16", "fp16 tensile",
            "stock fp16 library"),
    }.get(family, (family.replace("_", " "),))
    hits = []
    for entry in ledger.get("entries") or []:
        blob = " ".join(
            str(entry.get(k) or "")
            for k in ("id", "title", "repo", "kind")
        ).lower()
        if any(n in blob for n in needles):
            hits.append({
                "id": entry.get("id"),
                "title": entry.get("title"),
                "ledger": LEDGER_REL,
                "post_url": entry.get("post_url"),
                "status": entry.get("status"),
            })
    if not hits:
        return None
    return hits[0] if len(hits) == 1 else {"matches": hits, "ledger": LEDGER_REL}


def duplicate_search_placeholder(family):
    return {
        "status": "placeholder",
        "queries": list(DUPLICATE_QUERIES.get(family) or [
            f"{family} library exposure",
        ]),
        "matches": [],
        "note": (
            "Placeholder only. Duplicate search has not been run. "
            "Nothing posted upstream."
        ),
    }


def _throughput(value, unit, kind, evidence, boundary, **extra):
    if value is None:
        return None
    rec = {
        "value": value,
        "unit": unit,
        "kind": kind,
        "evidence": evidence,
        "boundary": boundary,
    }
    rec.update(extra)
    return rec


def left_on_table(raw, library_path):
    """Raw / library ratio, or UNVERIFIED. Never mix kinds."""
    if not raw or raw.get("value") is None:
        return {
            "status": "UNVERIFIED",
            "ratio": None,
            "reason": "raw-path throughput missing from repo evidence",
        }
    if not library_path or library_path.get("value") is None:
        return {
            "status": "UNVERIFIED",
            "ratio": None,
            "reason": "library-path throughput missing from repo evidence",
        }
    raw_kind = raw.get("kind")
    lib_kind = library_path.get("kind")
    if raw_kind != lib_kind:
        return {
            "status": "UNVERIFIED",
            "ratio": None,
            "reason": (
                f"measurement kinds differ ({raw_kind} vs {lib_kind}); "
                "kernel microbench is never mixed with library GEMM "
                "or workload numbers"
            ),
            "raw_kind": raw_kind,
            "library_kind": lib_kind,
        }
    if raw_kind == KIND_WORKLOAD or lib_kind == KIND_WORKLOAD:
        return {
            "status": "UNVERIFIED",
            "ratio": None,
            "reason": "workload tok/s is never mixed into a gap ratio",
        }
    if (raw.get("unit") or "") != (library_path.get("unit") or ""):
        return {
            "status": "UNVERIFIED",
            "ratio": None,
            "reason": (
                f"units differ ({raw.get('unit')} vs "
                f"{library_path.get('unit')})"
            ),
        }
    lib_val = float(library_path["value"])
    raw_val = float(raw["value"])
    if lib_val == 0:
        return {
            "status": "UNVERIFIED",
            "ratio": None,
            "reason": "library-path throughput is 0; ratio undefined",
        }
    ratio = raw_val / lib_val
    return {
        "status": "measured",
        "ratio": ratio,
        "raw": raw_val,
        "library": lib_val,
        "unit": raw.get("unit"),
        "kind": raw_kind,
        "reason": None,
    }


def _grab(pattern, blob, source, cast=float):
    match = re.search(pattern, blob, re.S)
    if not match:
        return None
    value = match.group(1)
    _require_in_text(blob, value, source)
    return cast(value)


def _unverified_level(note, evidence=None):
    rec = {"status": "UNVERIFIED", "note": note}
    if evidence:
        rec["evidence"] = evidence
    return rec


def _gfx1201_family_evidence(root):
    """Build three-level evidence for gfx1201 from in-repo records."""
    root = Path(root)
    why = _read_text(root / WHY_REL)
    camp = _read_text(root / CAMP_REL)
    profile = _read_json(root / PROFILE_GFX1201)
    substrate = profile.get("substrate") or {}
    iu4 = substrate.get("iu4_wmma") or {}
    iu8 = substrate.get("iu8_wmma") or {}
    sw = substrate.get("swmmac_2_4_sparse") or {}
    cells = profile.get("cells") or {}

    _require_in_text(why, "device-pass __has_builtin", WHY_REL)
    _require_in_text(why, "device pass answers HAS for all 11", WHY_REL)
    _require_in_text(why, "host-pass", WHY_REL)
    iu4_cur = substrate_records.current_dense(iu4)
    iu8_cur = substrate_records.current_dense(iu8)
    if iu4_cur.get("measured") is None:
        raise ValueError("chips/amd/gfx1201/profile.json iu4_wmma has no current settlement figure")
    if iu8_cur.get("measured") is None:
        raise ValueError("chips/amd/gfx1201/profile.json iu8_wmma has no current settlement figure")
    int4_cell = cells.get("int4") or {}
    if int4_cell.get("measured") != 36.295:
        raise ValueError("chips/amd/gfx1201/profile.json int4 cell != 36.295")
    _require_in_text(json.dumps(profile), "36.295", PROFILE_GFX1201)

    # Device-pass fixture reconstructed from the WHY log phrases so the
    # compiler helper sees labeled device-pass HAS, not a host-pass NO.
    iu4_probe = (
        "builtin: __builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12\n"
        "host_pass: UNVERIFIED\n"
        "device_pass: HAS\n"
        "source: campaigns/fp8-2000/WHY-PHASE-LOG.md "
        "(device-pass __has_builtin)\n"
    )
    sw_probe = (
        "builtin: __builtin_amdgcn_swmmac_*_w32 (11 variants)\n"
        "host_pass: NO\n"
        "device_pass: HAS\n"
        "source: WHY session 1 kept the host-pass NO; session 2 "
        "device pass answers HAS for all 11\n"
    )
    iu4_compiler = isa_diff.compiler_status_from_has_builtin(
        iu4_probe, builtin="iu4")
    sw_compiler = isa_diff.compiler_status_from_has_builtin(
        sw_probe, builtin="swmmac")
    if iu4_compiler["status"] != "HAS" or sw_compiler["status"] != "HAS":
        raise ValueError("device-pass compiler census failed for gfx1201 seeds")

    iu4_boundary = dict(iu4.get("boundary") or {})
    iu4_boundary["source_record"] = PROFILE_GFX1201
    iu8_boundary = dict(iu8.get("boundary") or {})
    iu8_boundary["source_record"] = PROFILE_GFX1201
    sw_boundary = dict(sw.get("boundary") or {})
    sw_boundary["source_record"] = WHY_REL
    int4_lib_boundary = dict(int4_cell.get("boundary") or {})
    int4_lib_boundary["source_record"] = PROFILE_GFX1201
    f16_entry = (profile.get("substrate") or {}).get("f16_wmma") or {}
    f16_dense = substrate_records.current_f16_dense(f16_entry).get("f32_acc_tf")

    lib_none_iu4 = {
        "status": "NONE",
        "version": "ROCm 7.2.4",
        "libraries": ["hipBLASLt", "rocBLAS", "rocWMMA"],
        "evidence": [PROFILE_GFX1201, WHY_REL],
        "note": iu4.get("library_exposure") or (
            "NONE: no hipBLASLt path in the campaign record, no rocWMMA "
            "iu4 instantiation in the ROCm 7.2.4 headers; raw builtin only"
        ),
    }
    lib_none_sw = {
        "status": "NONE",
        "version": "ROCm 7.2.4",
        "libraries": ["hipBLASLt", "rocBLAS", "rocWMMA"],
        "evidence": [WHY_REL, CAMP_REL],
        "note": (
            "rocWMMA 7.2.4 headers contain zero swmma mentions; no "
            "hipBLASLt path in the record; raw builtin only"
        ),
        "variants": list(SWMMAC_VARIANTS),
        "variant_count": 11,
    }
    compiler_iu4 = {
        "status": "HAS",
        "pass_checked": isa_diff.COMPILER_PASS,
        "builtin": iu4.get("builtin"),
        "emits": iu4.get("instruction"),
        "evidence": WHY_REL,
        "probe": iu4_compiler,
        "note": (
            "device-pass __has_builtin; compiles and emits "
            "v_wmma_i32_16x16x32_iu4"
        ),
    }
    compiler_sw = {
        "status": "HAS",
        "pass_checked": isa_diff.COMPILER_PASS,
        "builtin": "11 __builtin_amdgcn_swmmac_*_w32 signatures",
        "emits": "one v_swmmac_* per variant",
        "evidence": WHY_REL,
        "probe": sw_compiler,
        "note": (
            "Session 1 host-pass __has_builtin NO was a probe artifact; "
            "device pass answers HAS for all 11; each variant compiles "
            "and emits one v_swmmac_*"
        ),
        "variants": list(SWMMAC_VARIANTS),
        "variant_count": 11,
    }

    ev = {}
    ev["v_wmma_iu4"] = {
        "label": FAMILY_LABELS["v_wmma_iu4"],
        "silicon": {
            "status": "HAS",
            "instruction": iu4.get("instruction"),
            "evidence": [PROFILE_GFX1201, WHY_REL],
            "note": "v_wmma_i32_16x16x32_iu4 present in gfx1201 disassembly",
        },
        "compiler": compiler_iu4,
        "library": lib_none_iu4,
        "raw": _throughput(
            iu4_cur.get("measured"), "TOPS", KIND_MICROBENCH,
            PROFILE_GFX1201, iu4_boundary,
            label="rig-measured FB1 issue-rate bound"),
        "library_path": _throughput(
            int4_cell.get("measured"), "TOPS", KIND_LIBRARY_GEMM,
            PROFILE_GFX1201, int4_lib_boundary,
            label="emulated INT4 library/grid path",
            path_status=int4_cell.get("status"),
            shape="2048^3"),
        "counterpart_raw": _throughput(
            iu8_cur.get("measured"), "TOPS", KIND_MICROBENCH,
            PROFILE_GFX1201, iu8_boundary,
            label="IU8 dense same-rig counterpart"),
        "boundary": iu4_boundary,
        "evidence": [PROFILE_GFX1201, WHY_REL],
    }
    ev["v_wmma_iu8"] = {
        "label": FAMILY_LABELS["v_wmma_iu8"],
        "silicon": {
            "status": "HAS",
            "instruction": iu8.get("instruction"),
            "evidence": [PROFILE_GFX1201, WHY_REL],
        },
        "compiler": {
            "status": "HAS",
            "pass_checked": isa_diff.COMPILER_PASS,
            "emits": iu8.get("instruction"),
            "evidence": WHY_REL,
            "note": "IU8 control kernels emit v_wmma_i32_16x16x16_iu8",
        },
        "library": {
            "status": "HAS",
            "version": "ROCm 7.2.4",
            "libraries": ["hipBLASLt"],
            "evidence": [PROFILE_GFX1201],
            "note": iu8.get("note"),
        },
        "raw": _throughput(
            iu8_cur.get("measured"), "TOPS", KIND_MICROBENCH,
            PROFILE_GFX1201, iu8_boundary,
            label="rig-measured FB1 issue-rate bound"),
        "library_path": _throughput(
            (cells.get("int8") or {}).get("measured"), "TOPS",
            KIND_LIBRARY_GEMM, PROFILE_GFX1201,
            (cells.get("int8") or {}).get("boundary") or _boundary(
                source_record=PROFILE_GFX1201),
            label="INT8 library GEMM",
            path_status=(cells.get("int8") or {}).get("status"),
            shape="2048^3"),
        "boundary": iu8_boundary,
        "evidence": [PROFILE_GFX1201, WHY_REL],
    }
    ev["v_wmma_f16"] = {
        "label": FAMILY_LABELS["v_wmma_f16"],
        "silicon": {
            "status": "HAS",
            "instruction": "dense f16 WMMA 16x16x16",
            "evidence": WHY_REL,
            "note": "Dense f16 WMMA measured in the SWMMAC session rig",
        },
        "compiler": {
            "status": "HAS",
            "pass_checked": isa_diff.COMPILER_PASS,
            "evidence": WHY_REL,
            "note": "Dense f16 16x16x16 measured; clang suggested the K=16 name",
        },
        "library": {
            "status": "HAS",
            "version": "ROCm 7.2.4",
            "libraries": ["hipBLASLt"],
            "evidence": [PROFILE_GFX1201],
            "note": "gfx1201 fp16 cell status native",
        },
        "raw": _throughput(
            f16_dense, "TFLOPS", KIND_MICROBENCH, PROFILE_GFX1201,
            (f16_entry.get("boundary") or {}),
            label="rig-measured F16 dense F32-acc, 3072 waves x 4 chains"),
        "library_path": _throughput(
            (cells.get("fp16") or {}).get("measured"), "TFLOPS",
            KIND_LIBRARY_GEMM, PROFILE_GFX1201,
            (cells.get("fp16") or {}).get("boundary") or _boundary(
                source_record=PROFILE_GFX1201),
            label="FP16 library GEMM",
            path_status=(cells.get("fp16") or {}).get("status"),
            shape="2048^3"),
        "boundary": _boundary(
            device="gfx1201 (RX 9070 XT)", driver="in-tree amdgpu",
            rocm="7.2.4", clang=None,
            shape="16x16x16 WMMA tile (register-resident issue-rate bound)",
            date="2027-01-01", source_record=WHY_REL),
        "evidence": [WHY_REL, PROFILE_GFX1201],
    }
    ev["v_wmma"] = {
        "label": FAMILY_LABELS["v_wmma"],
        "silicon": {
            "status": "HAS",
            "evidence": [PROFILE_GFX1201, WHY_REL],
            "note": "IU4 and IU8 WMMA instructions confirmed on gfx1201",
        },
        "compiler": {
            "status": "HAS",
            "pass_checked": isa_diff.COMPILER_PASS,
            "evidence": WHY_REL,
        },
        "library": {
            "status": "PARTIAL",
            "version": "ROCm 7.2.4",
            "libraries": ["hipBLASLt", "rocWMMA"],
            "evidence": [PROFILE_GFX1201, WHY_REL],
            "note": (
                "IU8 / FP16 / FP8 library cells are native; IU4 WMMA "
                "library exposure NONE"
            ),
        },
        "raw": None,
        "library_path": None,
        "boundary": iu4_boundary,
        "evidence": [PROFILE_GFX1201, WHY_REL],
    }

    sparse_raw = {
        "v_swmmac_iu4": (
            substrate_records.current_sparse(sw, "iu4_16x16x64").get("measured"),
            "iu4 sparse K=64"),
        "v_swmmac_iu8": (
            substrate_records.current_sparse(sw, "iu8_16x16x32").get("measured"),
            "iu8 sparse"),
        "v_swmmac_f16": (
            substrate_records.current_sparse(sw, "f16_16x16x32").get("measured"),
            "f16 sparse"),
        "v_swmmac_fp8": (
            substrate_records.current_sparse(sw, "fp8_fp8_16x16x32").get("measured"),
            "fp8/bf8 sparse (fp8_fp8 measured)"),
    }
    for key, (value, _label) in sparse_raw.items():
        if value is None:
            raise ValueError(f"{key} missing settled sparse headline in profile")

    ev["v_swmmac"] = {
        "label": FAMILY_LABELS["v_swmmac"],
        "silicon": {
            "status": "HAS",
            "evidence": [WHY_REL, PROFILE_GFX1201],
            "note": (
                "roll-up: all 11 v_swmmac_* variants present in gfx1201 "
                "assembly; best variant v_swmmac_i32_16x16x64_iu4 "
                "(throughput lives on the v_swmmac_iu4 row)"
            ),
            "variants": list(SWMMAC_VARIANTS),
            "variant_count": 11,
            "best_variant": "v_swmmac_i32_16x16x64_iu4",
            "best_variant_row": "v_swmmac_iu4",
        },
        "compiler": compiler_sw,
        "library": lib_none_sw,
        "raw": None,
        "library_path": None,
        "boundary": sw_boundary,
        "evidence": [WHY_REL, CAMP_REL, PROFILE_GFX1201],
        "rollup": {
            "variant_count": 11,
            "best_variant": "v_swmmac_i32_16x16x64_iu4",
            "best_variant_row": "v_swmmac_iu4",
        },
    }
    for fam, (value, label) in sparse_raw.items():
        ev[fam] = {
            "label": FAMILY_LABELS[fam],
            "silicon": {
                "status": "HAS",
                "evidence": [WHY_REL],
                "note": label,
            },
            "compiler": compiler_sw,
            "library": lib_none_sw,
            "raw": _throughput(
                value, "TOPS", KIND_MICROBENCH, PROFILE_GFX1201, sw_boundary,
                label=f"{label} effective TOPS (rig-measured settlement)",
                measured_label="effective, 2:4 sparse"),
            "library_path": None,
            "boundary": sw_boundary,
            "evidence": [PROFILE_GFX1201, WHY_REL, CAMP_REL],
        }

    arch_isa = ARCH_MATRIX_ISA["gfx1201"]
    absent_note = (
        "ABSENT (not in RDNA4 ISA): gfx1201 / LLVM target gfx1201 is "
        "RDNA4; the RDNA4 ISA documents V_WMMA and V_SWMMAC and does "
        "not list this family"
    )
    for fam in arch_isa["absent"]:
        sources = [dict(src) for src in arch_isa["sources"]]
        level = {
            "status": "ABSENT",
            "display": "ABSENT (not in RDNA4 ISA)",
            "isa": arch_isa["isa"],
            "llvm_target": arch_isa["llvm_target"],
            "sources": sources,
            "note": absent_note,
        }
        ev[fam] = {
            "label": FAMILY_LABELS[fam],
            "silicon": dict(level),
            "compiler": {
                **level,
                "pass_checked": isa_diff.COMPILER_PASS,
            },
            "library": dict(level),
            "raw": None,
            "library_path": None,
            "boundary": _boundary(
                device="gfx1201 (RX 9070 XT)", rocm="7.2.4",
                source_record=RDNA4_ISA_DOC),
            "evidence": [RDNA4_ISA_DOC, RDNA4_ISA_PDF, LLVM_GFX1201_SPEC],
        }
    return ev


def _generic_unverified_evidence(device_label, families_note):
    ev = {}
    for fam in isa_diff.EXPOSURE_FAMILIES:
        ev[fam] = {
            "label": FAMILY_LABELS.get(fam, fam),
            "silicon": _unverified_level(families_note),
            "compiler": {
                "status": "UNVERIFIED",
                "pass_checked": isa_diff.COMPILER_PASS,
                "note": families_note,
            },
            "library": _unverified_level(families_note),
            "raw": None,
            "library_path": None,
            "boundary": _boundary(device=device_label, source_record=None),
            "evidence": [],
        }
    return ev


def _gfx1010_family_evidence(root):
    note = (
        "No in-repo three-level matrix-ISA census for gfx1010; "
        "missing stays UNVERIFIED"
    )
    ev = _generic_unverified_evidence("gfx1010 (RX 5700 XT)", note)
    profile = _read_json(Path(root) / PROFILE_GFX1010)
    fp16 = (profile.get("cells") or {}).get("fp16") or {}
    ev["stock_fp16_library"] = {
        "label": FAMILY_LABELS["stock_fp16_library"],
        "silicon": {
            "status": "UNVERIFIED",
            "note": "No gfx1010 WMMA/MFMA census in the repo record",
        },
        "compiler": {
            "status": "UNVERIFIED",
            "pass_checked": isa_diff.COMPILER_PASS,
            "note": "No gfx1010 device-pass compiler census in the repo record",
        },
        "library": {
            "status": "NONE",
            "version": "ROCm 7.2.4 stock",
            "libraries": ["hipBLASLt", "rocBLAS"],
            "evidence": [PROFILE_GFX1010],
            "note": (
                "Stock ROCm 7.2.4 ships no gfx1010 Tensile data for FP16; "
                "from-source rocBLAS is the measured route. Grid canonical "
                f"{fp16.get('measured')} TF is the from-source path, not stock."
            ),
        },
        "raw": None,
        "library_path": _throughput(
            fp16.get("measured"), "TFLOPS", KIND_LIBRARY_GEMM,
            PROFILE_GFX1010,
            _boundary(
                device="gfx1010 (RX 5700 XT)", rocm="7.2.4",
                driver="in-tree amdgpu", shape="2048^3 grid canonical",
                date="2026-12-12", source_record=PROFILE_GFX1010),
            label="from-source rocBLAS FP16 GEMM (not stock)",
            path_status=fp16.get("status")),
        "boundary": _boundary(
            device="gfx1010 (RX 5700 XT)", rocm="7.2.4",
            date="2026-12-12", source_record=PROFILE_GFX1010),
        "evidence": [PROFILE_GFX1010],
        "extra_row": True,
    }
    return ev


def family_evidence_for(sku_id, root):
    if sku_id == "rx-9070-xt":
        return _gfx1201_family_evidence(root)
    if sku_id == "rx-5700-xt":
        return _gfx1010_family_evidence(root)
    if sku_id == "ryzen-9-9900x3d":
        return _generic_unverified_evidence(
            "AMD Ryzen 9 9900X3D",
            "CPU device: AMDGPU matrix instruction families are not "
            "applicable; no CPU SIMD exposure census in the repo record",
        )
    if sku_id in ("strix-halo", "dgx-spark", "apple-m4-max"):
        return _generic_unverified_evidence(
            sku_id,
            "AI-box exposure census is unmeasured; missing stays UNVERIFIED",
        )
    raise KeyError(sku_id)


def _rank_key(row):
    lot = row.get("left_on_table") or {}
    if lot.get("status") == "measured" and lot.get("ratio") is not None:
        return (0, -float(lot["ratio"]), row["id"])
    # UNVERIFIED after every measured ratio. Inside UNVERIFIED, confirmed
    # library-NONE gaps with silicon HAS rank ahead of fully unverified
    # families so the seed exposures surface first.
    lib = (row.get("library") or {}).get("status")
    silicon = (row.get("silicon") or {}).get("status")
    if silicon == "ABSENT":
        bucket = 4
    elif lib == "NONE" and silicon == "HAS":
        bucket = 0
    elif lib == "NONE":
        bucket = 1
    elif lib == "PARTIAL":
        bucket = 2
    else:
        bucket = 3
    return (1, bucket, row["id"])


def _row_from_family(family, ev, census_row, ledger):
    raw = ev.get("raw")
    library_path = ev.get("library_path")
    silicon_status = ((census_row or {}).get("silicon") or ev.get("silicon") or {}).get("status")
    if silicon_status == "ABSENT":
        lot = {
            "status": "UNVERIFIED",
            "ratio": None,
            "reason": (
                "family ABSENT from this arch ISA; no throughput gap"
            ),
        }
    elif ev.get("rollup") and not raw:
        lot = {
            "status": "UNVERIFIED",
            "ratio": None,
            "reason": (
                "roll-up row; throughput lives on the variant rows"
            ),
        }
    else:
        lot = left_on_table(raw, library_path)
    row = {
        "id": family,
        "family": family,
        "label": ev.get("label") or FAMILY_LABELS.get(family, family),
        "silicon": census_row["silicon"] if census_row else ev.get("silicon"),
        "compiler": census_row["compiler"] if census_row else ev.get("compiler"),
        "library": census_row["library"] if census_row else ev.get("library"),
        "raw": raw,
        "library_path": library_path,
        "counterpart_raw": ev.get("counterpart_raw"),
        "left_on_table": lot,
        "upstream": match_upstream(family, ledger),
        "duplicate_search": duplicate_search_placeholder(family),
        "boundary": ev.get("boundary"),
        "evidence": ev.get("evidence") or [],
        "variants_measured": ev.get("variants_measured"),
        "rollup": ev.get("rollup"),
    }
    blob = json.dumps(row)
    if "BLOCKED" in blob:
        raise ValueError(f"BLOCKED leaked into gap row {family}")
    if raw and library_path:
        if raw.get("kind") == KIND_MICROBENCH and library_path.get("kind") in (
                KIND_LIBRARY_GEMM, KIND_WORKLOAD):
            if lot.get("status") == "measured":
                raise ValueError(
                    f"{family}: mixed kernel microbench with library/workload")
    return row


def build_gaps(device, *, root=None):
    root = Path(root) if root else repo_root()
    spec = resolve_sku(device, root)
    sku_id = spec["_sku_id"]
    evidence = family_evidence_for(sku_id, root)
    census_input = {
        fam: {
            "silicon": rec.get("silicon"),
            "compiler": rec.get("compiler"),
            "library": rec.get("library"),
        }
        for fam, rec in evidence.items()
        if fam in isa_diff.EXPOSURE_FAMILIES
    }
    census = {row["family"]: row for row in isa_diff.census_families(census_input)}
    ledger = load_ledger(root)
    rows = []
    for fam in isa_diff.EXPOSURE_FAMILIES:
        rows.append(_row_from_family(
            fam, evidence.get(fam) or {}, census.get(fam), ledger))
    extra = evidence.get("stock_fp16_library")
    if extra:
        extra_census = isa_diff.family_exposure_record(
            "stock_fp16_library",
            silicon=extra.get("silicon"),
            compiler=extra.get("compiler"),
            library=extra.get("library"),
        )
        rows.append(_row_from_family(
            "stock_fp16_library", extra, extra_census, ledger))
    finding = substrate_records.fp16_tt_finding(root)
    if finding and sku_id == "rx-9070-xt":
        rows.append({
            "id": "F-18669-fp16tt2048",
            "family": "F-18669-fp16tt2048",
            "label": "FP16 2048^3 TT/NN orientation cliff",
            "silicon": {"status": "HAS"},
            "compiler": {"status": "HAS"},
            "library": {"status": "HAS"},
            "raw": {
                "value": finding.get("tt_tf"),
                "unit": "TFLOPS",
                "kind": "library_gemm",
                "label": "TT 2048^3 settlement",
            },
            "library_path": {
                "value": finding.get("nn_tf"),
                "unit": "TFLOPS",
                "kind": "library_gemm",
                "label": "NN 2048^3 settlement",
            },
            "counterpart_raw": None,
            "left_on_table": {
                "status": "UNVERIFIED",
                "ratio": None,
                "reason": (
                    "TT vs NN orientation cliff; not a silicon-ceiling gap"
                ),
            },
            "upstream": {
                "id": finding.get("id"),
                "title": finding.get("title"),
                "ledger": LEDGER_REL,
                "status": finding.get("status"),
            },
            "duplicate_search": {
                "status": "from_ledger",
                **((finding.get("entry") or {}).get("duplicate_search") or {}),
            },
            "boundary": {
                "device": "gfx1201 (RX 9070 XT)",
                "shape": "2048^3",
                "source_record": LEDGER_REL,
            },
            "evidence": [LEDGER_REL, PROFILE_GFX1201],
            "note": finding.get("title"),
        })
    rows.sort(key=_rank_key)
    for i, row in enumerate(rows, start=1):
        row["rank"] = i
    report = {
        "schema": 1,
        "device_query": device,
        "sku": spec.get("sku"),
        "sku_id": sku_id,
        "arch": spec.get("arch"),
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "compiler_pass_rule": (
            "Compiler acceptance is the device-pass __has_builtin / "
            "compile-and-emit result. A host-pass NO is not a "
            "compiler-not-exposed verdict."
        ),
        "mix_rule": (
            "Left-on-the-table = raw / library only when both numbers "
            "exist and share kind and unit. Kernel microbench is never "
            "mixed with library GEMM or workload tok/s. Otherwise "
            "UNVERIFIED."
        ),
        "rank_rule": (
            "Rank by measured left-on-the-table ratio (highest first), "
            "then UNVERIFIED rows. Families ABSENT from the arch ISA "
            "rank below real gaps."
        ),
        "upstream_rule": (
            "upstream points at findings-ledger.json when a matching "
            "entry exists. duplicate_search is a placeholder. Nothing "
            "is posted upstream."
        ),
        "rows": rows,
    }
    blob = json.dumps(report)
    if "BLOCKED" in blob:
        raise ValueError("BLOCKED leaked into gaps report")
    if "tok/s" in blob and any(
            (r.get("raw") or {}).get("kind") == KIND_MICROBENCH
            for r in rows):
        # tok/s may appear in rule text; forbid it on measurement fields.
        for r in rows:
            for side in ("raw", "library_path"):
                rec = r.get(side) or {}
                if rec.get("unit") in ("tok/s", "t/s"):
                    raise ValueError("tok/s mixed into a gap measurement")
    return report


def _fmt_level(level):
    if not level:
        return "UNVERIFIED"
    return level.get("display") or level.get("status") or "UNVERIFIED"


def _fmt_thr(rec):
    if not rec or rec.get("value") is None:
        return "—"
    unit = rec.get("unit") or ""
    kind = rec.get("kind") or ""
    label = rec.get("measured_label") or rec.get("label")
    text = f"{rec['value']} {unit}".strip()
    bits = [text]
    if label:
        bits.append(label)
    if kind:
        bits.append(kind)
    return "; ".join(bits)


def _fmt_lot(lot):
    if not lot:
        return "UNVERIFIED"
    if lot.get("status") == "measured" and lot.get("ratio") is not None:
        return f"{lot['ratio']:.4g}x"
    return "UNVERIFIED"


def render_table(report):
    lines = [
        f"AnyChip exposure gaps — {report.get('sku')} ({report.get('device_query')})",
        f"arch: {report.get('arch')}  generated: {report.get('generated')}",
        report["compiler_pass_rule"],
        report["mix_rule"],
        report["rank_rule"],
        "",
        f"{'Rk':<3} {'Family':<22} {'Silicon':<28} {'Compiler':<28} "
        f"{'Library':<28} {'Left-on-table':<14} {'Raw':<28} Library path",
        "-" * 140,
    ]
    for row in report["rows"]:
        raw = _fmt_thr(row.get("raw"))
        libp = _fmt_thr(row.get("library_path"))
        lines.append(
            f"{row['rank']:<3} {row['id']:<22} "
            f"{_fmt_level(row.get('silicon')):<28} "
            f"{_fmt_level(row.get('compiler')):<28} "
            f"{_fmt_level(row.get('library')):<28} "
            f"{_fmt_lot(row.get('left_on_table')):<14} "
            f"{raw:<28} {libp}"
        )
        rollup = row.get("rollup") or {}
        if rollup:
            lines.append(
                f"    roll-up: variant_count={rollup.get('variant_count')}; "
                f"best variant {rollup.get('best_variant')} "
                f"(row {rollup.get('best_variant_row')})"
            )
        silicon = row.get("silicon") or {}
        if silicon.get("status") == "ABSENT":
            srcs = silicon.get("sources") or []
            urls = ", ".join(s.get("url") for s in srcs if s.get("url"))
            lines.append(
                f"    silicon: {silicon.get('display')}; "
                f"isa={silicon.get('isa')}; llvm_target={silicon.get('llvm_target')}; "
                f"sources: {urls}"
            )
        lot = row.get("left_on_table") or {}
        if lot.get("status") != "measured" and lot.get("reason"):
            lines.append(f"    UNVERIFIED: {lot['reason']}")
        if row.get("counterpart_raw"):
            cp = row["counterpart_raw"]
            lines.append(
                f"    counterpart raw: {cp.get('value')} {cp.get('unit')} "
                f"({cp.get('label')}; {cp.get('kind')})"
            )
        up = row.get("upstream")
        up_s = "none in findings-ledger.json" if not up else json.dumps(up)
        lines.append(f"    upstream: {up_s}")
        ds = row.get("duplicate_search") or {}
        lines.append(
            f"    duplicate-search: {ds.get('status')} "
            f"(placeholder; nothing posted)"
        )
        b = row.get("boundary") or {}
        if (row.get("raw") or {}).get("value") is not None:
            lines.append(
                f"    boundary: device={b.get('device')}; "
                f"rocm={b.get('rocm')}; shape={b.get('shape')}; "
                f"date={b.get('date')}; source={b.get('source_record')}"
            )
    lines.append("")
    lines.append(f"rows: {len(report['rows'])}")
    return "\n".join(lines) + "\n"


def write_json(report, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"gaps-{report['sku_id']}.json"
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path


def report_card_rows(gaps_report):
    """Rows for the silicon report card Exposure gaps section."""
    rows = []
    for gap in gaps_report["rows"]:
        lib_status = (gap.get("library") or {}).get("status")
        silicon = (gap.get("silicon") or {}).get("status")
        compiler = (gap.get("compiler") or {}).get("status")
        lot = gap.get("left_on_table") or {}
        evidence = None
        ev = gap.get("evidence") or []
        if ev:
            evidence = ev[0]
        note_bits = [
            f"silicon {silicon}",
            f"compiler {compiler} (device pass)",
            f"library {lib_status}",
        ]
        if gap.get("rollup"):
            ru = gap["rollup"]
            note_bits.append(
                f"roll-up variant_count {ru.get('variant_count')}; "
                f"best variant {ru.get('best_variant')}"
            )
        if (gap.get("silicon") or {}).get("status") == "ABSENT":
            silicon_rec = gap.get("silicon") or {}
            note_bits.append(silicon_rec.get("display") or "ABSENT")
            for src in silicon_rec.get("sources") or []:
                if src.get("url"):
                    note_bits.append(src["url"])
        if gap.get("raw") and gap["raw"].get("value") is not None:
            raw = gap["raw"]
            note_bits.append(
                f"raw {raw['value']} {raw.get('unit')} ({raw.get('kind')})")
        if gap.get("library_path") and gap["library_path"].get("value") is not None:
            lp = gap["library_path"]
            note_bits.append(
                f"library path {lp['value']} {lp.get('unit')} ({lp.get('kind')})")
        if gap.get("counterpart_raw"):
            cp = gap["counterpart_raw"]
            note_bits.append(
                f"counterpart {cp.get('value')} {cp.get('unit')} "
                f"{cp.get('label')}")
        if lot.get("status") == "measured":
            note_bits.append(f"left on table {lot['ratio']:.4g}x")
        else:
            note_bits.append(
                "left on table UNVERIFIED"
                + (f" ({lot.get('reason')})" if lot.get("reason") else "")
            )
        if (gap.get("library") or {}).get("note"):
            note_bits.append(gap["library"]["note"])
        if (gap.get("compiler") or {}).get("note"):
            note_bits.append(gap["compiler"]["note"])
        up = gap.get("upstream")
        note_bits.append(
            "upstream " + (up.get("id") if isinstance(up, dict) and up.get("id")
                           else "none in findings-ledger.json")
        )
        note_bits.append("duplicate-search placeholder; nothing posted")
        measured = lib_status if lib_status not in ("UNVERIFIED", None) else None
        if gap["id"] == "stock_fp16_library":
            claimed = "HAS"
        elif silicon == "ABSENT":
            claimed = "ABSENT"
            measured = "ABSENT"
        else:
            claimed = "HAS" if silicon == "HAS" else None
        rows.append({
            "section": "exposure_gaps",
            "id": gap["id"],
            "label": gap["label"],
            "claimed_field": None,
            "claimed": claimed,
            "measured": measured,
            "unit": None,
            "compare": "presence",
            "kind": "exposure",
            "verdict": None,  # filled by report_card.grade
            "evidence": evidence,
            "boundary": gap.get("boundary"),
            "note": ". ".join(note_bits),
            "hold": False,
            "measured_label": None,
            "library_exposure": lib_status,
            "rank": gap.get("rank"),
            "silicon": (gap.get("silicon") or {}).get("display") or silicon,
            "compiler": (gap.get("compiler") or {}).get("display") or compiler,
            "left_on_table": lot,
            "upstream": up,
            "duplicate_search": gap.get("duplicate_search"),
            "gap": gap,
        })
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description="AnyChip exposure-gap report")
    ap.add_argument("device", help="gfx1201, gfx1010, 9900x3d, or SKU slug")
    ap.add_argument("--json", action="store_true",
                    help="print the gaps object as JSON")
    ap.add_argument("--out", default="results",
                    help="directory for the JSON record (default results, gitignored)")
    ap.add_argument("--no-write", action="store_true",
                    help="print only; do not write the JSON record")
    ap.add_argument("--update-committed", action="store_true",
                    help="maintainer: write reports/gaps-<sku>.json")
    args = ap.parse_args(argv)
    if args.update_committed:
        args.out = "reports"
    try:
        report = build_gaps(args.device)
    except KeyError as exc:
        print(f"anychip gaps: {exc}", file=sys.stderr)
        return 2
    except ValueError as exc:
        print(f"anychip gaps: {exc}", file=sys.stderr)
        return 2
    written = None
    if not args.no_write:
        written = write_json(report, args.out)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True, default=str))
    else:
        sys.stdout.write(render_table(report))
        if written:
            sys.stdout.write(f"wrote {written}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
