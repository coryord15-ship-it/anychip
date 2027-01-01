"""Strix Halo bandwidth-capped roofline model.

The model is built now. Live data stays UNVERIFIED until the box
exists. No measured bandwidth, peak, or efficiency is invented.
Published claims, if later filled, must carry a source and are not
live measurements.
"""
from __future__ import annotations

from dtype_matrix.common import FIXTURE_LABEL, assert_not_blocked

MODEL_ID = "strix-halo-bw-capped-roofline-v1"

# Model slots. Values stay null until a sourced claim or a live run.
# Do not fill these with guessed GB/s or TFLOPS.
MODEL_SLOTS = {
    "device": "strix-halo",
    "arch_hint": "gfx1151",
    "memory": "unified",
    "bandwidth_cap_gbs": None,
    "bandwidth_cap_source": None,
    "compute_roofs": {},
    "live_bandwidth_gbs": None,
    "live_data": "UNVERIFIED",
    "box_exists": False,
}


def roofline_point(*, flops, bytes_moved, bandwidth_gbs, compute_roof):
    """Classic min(compute, bandwidth) roof. Inputs must be provided.

    This helper does not invent card constants. Callers that lack a
    sourced or measured bandwidth leave the result UNVERIFIED.
    """
    if bandwidth_gbs in (None, 0) or compute_roof in (None, 0):
        return {
            "roofline": None,
            "bound": None,
            "verification": "UNVERIFIED",
            "reason": "bandwidth cap or compute roof is unset",
        }
    if not bytes_moved:
        return {
            "roofline": None,
            "bound": None,
            "verification": "UNVERIFIED",
            "reason": "bytes_moved is unset",
        }
    bw_roof = (float(flops) / float(bytes_moved)) * float(bandwidth_gbs)
    compute = float(compute_roof)
    roof = min(compute, bw_roof)
    bound = "compute" if compute <= bw_roof else "bandwidth"
    return {
        "roofline": roof,
        "compute_roof": compute,
        "bandwidth_roof": bw_roof,
        "bound": bound,
        "verification": "UNVERIFIED",
    }


def build_model(*, fixture=False):
    rec = {
        "schema": 1,
        "model_id": MODEL_ID,
        "title": "Strix Halo bandwidth-capped roofline",
        "formula": (
            "roofline = min(compute_roof, arithmetic_intensity * bandwidth_cap); "
            "arithmetic_intensity = flops / bytes_moved"
        ),
        "slots": dict(MODEL_SLOTS),
        "live_data": "UNVERIFIED",
        "verification": "UNVERIFIED",
        "box_exists": False,
        "note": (
            "Model is implemented. Live Strix Halo bandwidth, clocks, and "
            "roofs stay UNVERIFIED until the box exists. No measured "
            "numbers are recorded here."
        ),
        "fixture": bool(fixture),
        "label": FIXTURE_LABEL if fixture else None,
        "metrics": {},
    }
    return assert_not_blocked(rec, "strix_halo")


def fixture_model():
    rec = build_model(fixture=True)
    rec["label"] = FIXTURE_LABEL
    rec["note"] = (
        "FIXTURE DATA. Model structure only. Live Strix Halo data "
        "UNVERIFIED until the box exists."
    )
    return rec
