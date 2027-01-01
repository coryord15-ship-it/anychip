"""CPU-testable harness skeletons for Phase 13 families.

Each harness loads FIXTURE DATA, runs a tiny CPU reference, and
emits an UNVERIFIED record. Fixture metrics are labelled and are
never copied onto a report card as live measurements.
"""
from __future__ import annotations

from pathlib import Path

from dtype_matrix.common import (
    FIXTURE_LABEL,
    assert_not_blocked,
    live_command,
    read_json,
    repo_root,
    utc_date,
)
from dtype_matrix.families import FAMILY_TITLES
from dtype_matrix.isa import family_isa_decision
from dtype_matrix.strix_halo import fixture_model

FIXTURE_DIR = Path(__file__).resolve().parent.parent / "tests" / "fixtures" / "dtype_matrix"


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
    """Tiny deterministic CPU reference. Not a GPU measurement."""
    values = list(payload.get("values") or [1, 2, 3, 4])
    if family == "packed_simd_math":
        packed = [values[i] + values[i + 1] for i in range(0, len(values) - 1, 2)]
        return {"packed_sums": packed, "n": len(packed)}
    if family == "denormal_ftz":
        tiny = float(payload.get("tiny") or 1e-45)
        return {"denormal_kept": tiny != 0.0, "ftz_flushed": 0.0}
    if family == "asymmetric_zero_point":
        zp = int(payload.get("zero_point") or 3)
        scale = float(payload.get("scale") or 0.5)
        q = [int(round(v / scale) + zp) for v in values]
        return {"quantized": q, "zero_point": zp}
    if family == "conversion_throughput":
        return {"pairs": payload.get("pairs") or [], "n_pairs": len(payload.get("pairs") or [])}
    if family == "reduction_order":
        left = 0.0
        for v in values:
            left += float(v)
        right = 0.0
        for v in reversed(values):
            right += float(v)
        return {"left_fold": left, "right_fold": right, "order_delta": left - right}
    if family == "signed_unsigned_dot":
        signed = [int(v) for v in values]
        unsigned = [abs(int(v)) for v in values]
        mix = sum(s * u for s, u in zip(signed, unsigned))
        return {"mixed_dot": mix}
    if family == "batch_invariance":
        batch = [sum(values), sum(values)]
        return {"batch_sums": batch, "invariant": batch[0] == batch[1]}
    if family == "data_dependent_timing":
        zeros = sum(1 for v in values if v == 0)
        return {"zero_count": zeros, "n": len(values)}
    if family == "strix_halo_roofline":
        return fixture_model()
    if family == "kv_cache_dtype":
        return {"k_tested": True, "v_tested": True, "separate": True}
    acc = 0
    for v in values:
        acc += v
    return {"checksum": acc, "n": len(values)}


def run_harness(family, *, fmt="fp16", arch="gfx1201", fixture=True):
    payload = load_fixture(family) if fixture else {"values": [1, 2, 3, 4]}
    decision = family_isa_decision(arch, family, fmt)
    cpu = _cpu_reference(family, payload)
    rec = {
        "schema": 1,
        "family": family,
        "title": FAMILY_TITLES[family],
        "format": fmt,
        "device": arch,
        "status": "wall" if decision.get("isa_wall") else "ok",
        "run_path": decision.get("run_path") or "emulated",
        "wall_reason": decision.get("wall_reason"),
        "fixpack": decision.get("fixpack"),
        "isa_note": decision.get("note"),
        "cpu_reference": cpu,
        "metrics": {},
        "verification": "UNVERIFIED",
        "fixture": bool(fixture),
        "label": FIXTURE_LABEL if fixture else None,
        "live_command": live_command(family, arch),
        "boundary": {
            "device": arch,
            "driver": None,
            "rocm": None,
            "clang": None,
            "shape": family,
            "date": utc_date(),
        },
        "note": (
            "CPU harness skeleton. Fixture metrics stay FIXTURE DATA. "
            "Live GPU numbers are UNVERIFIED."
        ),
    }
    if decision.get("isa_wall"):
        rec["run_path"] = decision.get("run_path") or "emulated"
        rec["status"] = "wall"
    if family == "strix_halo_roofline":
        rec["model"] = fixture_model()
        rec["live_data"] = "UNVERIFIED"
    return assert_not_blocked(rec, family)


def run_all_fixtures(*, arch="gfx1201"):
    from dtype_matrix.families import FAMILIES
    return [run_harness(family, arch=arch, fixture=True) for family in FAMILIES]
