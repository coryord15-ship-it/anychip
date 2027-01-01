"""Ray tracing throughput by scene type.

Scene types: primary, shadow, reflection, path. Hardware RT pipeline
numbers stay labelled as such; a missing VK_KHR_ray_tracing_pipeline
is a recorded wall, not a software fallback mixed into the same row.
"""
from __future__ import annotations

from gpu_probes.common import (
    LIVE_COMMANDS,
    boundary,
    ok_record,
    utc_date,
    wall_record,
)

FAMILY = "ray_tracing"
KIND = "kernel_microbench"
SCENE_TYPES = ("primary", "shadow", "reflection", "path")
RT_FEATURE_TOKENS = (
    "VK_KHR_ray_tracing_pipeline",
    "VK_KHR_acceleration_structure",
    "rayTracingPipeline",
    "accelerationStructure",
)


def parse_rt_features(text):
    blob = text or ""
    found = {}
    for token in RT_FEATURE_TOKENS:
        hit = None
        for line in blob.splitlines():
            if token in line:
                hit = line.strip()
                break
        if hit is None:
            found[token] = None
            continue
        lowered = hit.lower()
        if "true" in lowered or token.startswith("VK_"):
            found[token] = True if "false" not in lowered else False
        else:
            found[token] = hit
    return found


def parse_scene_throughput(payload):
    scenes = {}
    raw = (payload or {}).get("scenes") or {}
    for name in SCENE_TYPES:
        row = raw.get(name) or {}
        scenes[name] = {
            "mrays_s": row.get("mrays_s"),
            "rays": row.get("rays"),
            "kind": row.get("kind") or KIND,
            "hardware_rt": row.get("hardware_rt"),
        }
    return scenes


def score_fixture(payload, *, sku_id=None, device=None):
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    features = parse_rt_features(payload.get("vulkaninfo") or "")
    scenes = parse_scene_throughput(payload)
    measured = any(scenes[name]["mrays_s"] is not None for name in SCENE_TYPES)
    if payload.get("status") == "wall" or (
            not measured and not any(v is True for v in features.values())):
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "ray tracing probe produced no fields",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
        )
    metrics = {
        "features": features,
        "scenes": scenes,
        "kind": KIND,
    }
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "rt-scenes",
        date=payload.get("date") or utc_date(),
        source_record=payload.get("source_record"),
    )
    return ok_record(
        FAMILY, metrics,
        device=device or payload.get("device"),
        sku_id=sku_id or payload.get("sku_id"),
        fixture=fixture,
        kind=KIND,
        evidence=payload.get("evidence") or payload.get("source_record"),
        note=payload.get("note") or (
            "Ray-tracing kernel throughput by scene type. "
            "Not mixed with game frame rates."),
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def live_command():
    return LIVE_COMMANDS[FAMILY]
