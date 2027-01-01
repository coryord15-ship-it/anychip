"""Graphics pipeline family: raster/shader throughput, texture filter
precision, shader-compiler output quality (ISA size, VGPR, spills).

Live path uses the Phase 1 Vulkan adapter plus vulkaninfo and, when
present, the documented probe binary. Parsing and scoring are
CPU-testable from fixture text.
"""
from __future__ import annotations

from gpu_probes.common import (
    LIVE_COMMANDS,
    boundary,
    first_number,
    ok_record,
    utc_date,
    wall_record,
)

FAMILY = "graphics_pipeline"
KIND = "kernel_microbench"

FEATURE_KEYS = (
    "fillModeNonSolid",
    "samplerAnisotropy",
    "shaderFloat64",
    "pipelineStatisticsQuery",
    "occlusionQueryPrecise",
    "shaderStorageImageExtendedFormats",
)


def parse_vulkaninfo_features(text):
    """Extract a bounded set of graphics feature bits from vulkaninfo."""
    found = {}
    blob = text or ""
    for key in FEATURE_KEYS:
        token = None
        for line in blob.splitlines():
            if key in line:
                token = line.strip()
                break
        if token is None:
            found[key] = None
            continue
        lowered = token.lower()
        if "true" in lowered or "= 1" in lowered or ": 1" in lowered:
            found[key] = True
        elif "false" in lowered or "= 0" in lowered or ": 0" in lowered:
            found[key] = False
        else:
            found[key] = token
    return found


def parse_shader_stats(text):
    """Parse RADV/ACO-style shader stats: ISA bytes, VGPR, spills.

    Accepts lines such as:
      shader stats: size=1234 vgpr=32 sgpr=16 spills=0
      ISA size: 1234
      VGPRs: 32
      spills: 0
    Missing fields stay None. Numbers are taken verbatim.
    """
    rec = {"isa_bytes": None, "vgpr": None, "sgpr": None, "spills": None,
           "lines": []}
    for line in (text or "").splitlines():
        stripped = line.strip()
        lower = stripped.lower()
        if not any(tok in lower for tok in (
                "shader stats", "isa size", "vgpr", "sgpr", "spill",
                "scratch")):
            continue
        rec["lines"].append(stripped)
        if "isa size" in lower or "size=" in lower or "code size" in lower:
            num = first_number(stripped.split(":")[-1] if ":" in stripped
                               else stripped)
            if rec["isa_bytes"] is None and num is not None:
                rec["isa_bytes"] = int(num)
        if "vgpr" in lower:
            num = first_number(stripped)
            if rec["vgpr"] is None and num is not None:
                rec["vgpr"] = int(num)
        if "sgpr" in lower:
            num = first_number(stripped)
            if rec["sgpr"] is None and num is not None:
                rec["sgpr"] = int(num)
        if "spill" in lower or "scratch" in lower:
            num = first_number(stripped)
            if rec["spills"] is None and num is not None:
                rec["spills"] = int(num)
    return rec


def parse_throughput_json(data):
    """Read raster/shader throughput fields from a probe JSON object."""
    data = data or {}
    return {
        "raster_mpix_s": data.get("raster_mpix_s"),
        "shader_gflops": data.get("shader_gflops"),
        "triangles": data.get("triangles"),
        "resolution": data.get("resolution"),
        "kind": data.get("kind") or KIND,
    }


def texture_filter_error(samples, reference):
    """Max abs error of filtered samples vs a CPU reference pair list.

    samples and reference are equal-length sequences of floats.
    Returns None when either side is missing.
    """
    if samples is None or reference is None:
        return None
    if len(samples) != len(reference) or not samples:
        return None
    return max(abs(float(a) - float(b)) for a, b in zip(samples, reference))


def score_fixture(payload, *, sku_id=None, device=None):
    """Score a labelled graphics-pipeline fixture or live dump."""
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    features = parse_vulkaninfo_features(payload.get("vulkaninfo") or "")
    stats = parse_shader_stats(payload.get("shader_stats") or "")
    throughput = parse_throughput_json(payload.get("throughput") or {})
    tex_err = texture_filter_error(
        payload.get("texture_samples"), payload.get("texture_reference"))
    metrics = {
        "features": features,
        "isa_bytes": stats["isa_bytes"],
        "vgpr": stats["vgpr"],
        "sgpr": stats["sgpr"],
        "spills": stats["spills"],
        "raster_mpix_s": throughput["raster_mpix_s"],
        "shader_gflops": throughput["shader_gflops"],
        "texture_filter_max_abs_err": tex_err,
        "kind": KIND,
    }
    measured_any = any(
        metrics[k] is not None
        for k in ("isa_bytes", "vgpr", "spills", "raster_mpix_s",
                  "shader_gflops", "texture_filter_max_abs_err")
    )
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "offscreen-rgba8",
        date=payload.get("date") or utc_date(),
        source_record=payload.get("source_record"),
    )
    if payload.get("status") == "wall" or (
            not measured_any and not any(v is not None for v in features.values())):
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "graphics pipeline probe produced no fields",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
        )
    return ok_record(
        FAMILY, metrics,
        device=device or payload.get("device"),
        sku_id=sku_id or payload.get("sku_id"),
        fixture=fixture,
        kind=KIND,
        evidence=payload.get("evidence") or payload.get("source_record"),
        note=payload.get("note") or (
            "Kernel microbenchmark of the graphics pipeline. "
            "Not mixed with real-workload frame rates."),
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def live_command():
    return LIVE_COMMANDS[FAMILY]
