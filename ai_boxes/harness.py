"""CPU-testable harness skeletons for Phase 11 families.

Each harness loads FIXTURE DATA, runs a tiny CPU reference, and emits
an UNVERIFIED record. Fixture metrics are labelled and are never copied
onto a report card as live measurements. Kernel TF/TOPS stay separate
from workload tok/s.
"""
from __future__ import annotations

from pathlib import Path

from ai_boxes.boxes import box_meta
from ai_boxes.common import (
    FIXTURE_LABEL,
    KERNEL_KIND,
    WORKLOAD_KIND,
    assert_not_blocked,
    live_command,
    read_json,
    utc_date,
)
from ai_boxes.families import FAMILIES, FAMILY_TITLES
from dtype_matrix.strix_halo import fixture_model, roofline_point

FIXTURE_DIR = (
    Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "ai_boxes"
)


def fixture_path(family):
    return FIXTURE_DIR / f"{family}.json"


def load_fixture(family):
    path = fixture_path(family)
    data = read_json(path)
    if not data.get("fixture"):
        raise ValueError(f"{path}: fixture must set fixture=true")
    label = data.get("label") or ""
    if "FIXTURE DATA" not in label:
        raise ValueError(f"{path}: fixture must be labelled FIXTURE DATA")
    return data


def _cpu_reference(family, payload):
    """Tiny deterministic CPU reference. Not a live box measurement."""
    values = list(payload.get("values") or [1, 2, 3, 4])
    if family == "unified_memory":
        advertised = payload.get("advertised_gb")
        usable = payload.get("gpu_usable_gb")
        return {
            "advertised_gb": advertised,
            "gpu_usable_gb": usable,
            "largest_model_loaded": payload.get("largest_model_loaded"),
            "slots_only": True,
        }
    if family == "bandwidth_roofline":
        point = roofline_point(
            flops=payload.get("flops"),
            bytes_moved=payload.get("bytes_moved"),
            bandwidth_gbs=payload.get("bandwidth_gbs"),
            compute_roof=payload.get("compute_roof"),
        )
        model = fixture_model()
        decode = payload.get("decode_tok_s")
        bound = payload.get("bandwidth_bound_tok_s")
        pct = None
        if decode not in (None, "") and bound not in (None, 0, ""):
            pct = 100.0 * float(decode) / float(bound)
        return {
            "roofline_point": point,
            "strix_halo_model": model,
            "decode_pct_of_bandwidth_bound": pct,
            "kernel_kind": KERNEL_KIND,
            "workload_kind": WORKLOAD_KIND,
        }
    if family == "prefill_vs_decode":
        return {
            "prefill": {"kind": WORKLOAD_KIND, "unit": "tok/s", "value": None},
            "decode": {"kind": WORKLOAD_KIND, "unit": "tok/s", "value": None},
            "reported_separately": True,
        }
    if family == "long_context_falloff":
        contexts = list(payload.get("contexts") or [8192, 32768, 131072])
        return {
            "contexts": contexts,
            "speed": {str(c): None for c in contexts},
            "kv_cache_bytes": {str(c): None for c in contexts},
        }
    if family == "backend_shootout":
        return {
            "backends": list(payload.get("backends") or []),
            "wrong_kernel_pick": payload.get("wrong_kernel_pick"),
            "kernel_column": KERNEL_KIND,
            "workload_column": WORKLOAD_KIND,
        }
    if family == "npu_reality":
        return {
            "npu": payload.get("npu"),
            "what_runs": None,
            "shipping_apps_use_npu": None,
            "exposure_gap": "UNVERIFIED",
        }
    if family == "native_vs_emulated_formats":
        formats = list(payload.get("formats") or
                       ["fp16", "bf16", "fp8", "int8", "int4"])
        return {
            "formats": formats,
            "paths": {fmt: "UNVERIFIED" for fmt in formats},
            "dtype_matrix_reuse": True,
        }
    if family == "small_chassis_thermals":
        return {
            "duration_s": 1800,
            "power_modes": list(payload.get("power_modes") or []),
            "throttle_onset_s": None,
        }
    if family == "two_box_clustering":
        return {
            "links": list(payload.get("links") or []),
            "pipeline_split": None,
            "tensor_split": None,
            "scaling_efficiency": None,
        }
    if family == "sharing_the_box":
        return {
            "concurrent_requests": payload.get("concurrent_requests"),
            "side_by_side": payload.get("side_by_side"),
            "swap_cliff": None,
        }
    if family == "perf_per_watt_idle":
        return {
            "perf_per_watt": None,
            "idle_draw_w": None,
            "kernel_kind": KERNEL_KIND,
            "workload_kind": WORKLOAD_KIND,
        }
    if family == "non_chat_workloads":
        return {
            "image_gen": None,
            "video_gen": None,
            "shader_compile": None,
            "asset_bake": None,
        }
    acc = 0
    for v in values:
        acc += v
    return {"checksum": acc, "n": len(values)}


def run_harness(family, *, box="strix-halo", fixture=True):
    if family not in FAMILIES:
        raise KeyError(family)
    meta = box_meta(box)
    payload = load_fixture(family) if fixture else {"values": [1, 2, 3, 4]}
    cpu = _cpu_reference(family, payload)
    rec = {
        "schema": 1,
        "family": family,
        "title": FAMILY_TITLES[family],
        "box": box,
        "device": meta.get("arch"),
        "status": "ok",
        "run_path": "emulated",
        "cpu_reference": cpu,
        "metrics": {},
        "kernel_metrics": {},
        "workload_metrics": {},
        "verification": "UNVERIFIED",
        "fixture": bool(fixture),
        "label": FIXTURE_LABEL if fixture else None,
        "live_command": live_command(family, box),
        "counting_basis": "tops_v1: instr/s x dense-equivalent MACs x 2",
        "counting_basis_id": "tops_v1",
        "boundary": {
            "device": box,
            "driver": None,
            "rocm": None,
            "clang": None,
            "shape": family,
            "date": utc_date(),
        },
        "note": (
            "CPU harness skeleton. Fixture metrics stay FIXTURE DATA. "
            "Live box numbers are UNVERIFIED. Kernel-bench TF/TOPS are "
            "never mixed with real-generation tok/s."
        ),
    }
    if family == "bandwidth_roofline":
        rec["strix_halo_model"] = fixture_model()
        rec["live_data"] = "UNVERIFIED"
    if family == "npu_reality" and not meta.get("npu"):
        rec["status"] = "wall"
        rec["wall_reason"] = (
            "DGX Spark publishes no discrete NPU; the NPU reality check "
            "records that wall"
        )
    return assert_not_blocked(rec, family)


def run_all_fixtures(*, box="strix-halo"):
    return [run_harness(family, box=box, fixture=True) for family in FAMILIES]
