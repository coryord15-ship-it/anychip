"""Feed Phase 6 records into the report card Graphics / media section."""
from __future__ import annotations

from gpu_probes.common import (
    FAMILIES,
    UNMEASURED_NOTE,
    load_records,
    sku_id_for_device,
)

GRAPHICS_MEDIA_INTRO = (
    "Fed from Phase 6 GPU probe records (`anychip gpu-probes`). "
    "Claimed codec rows stay listed. A row with no live measurement "
    "is UNVERIFIED. Fixture records are never copied onto this card. "
    "Kernel microbenchmarks are not mixed with real-workload numbers."
)

CODEC_ROWS = (
    ("codec_h264_decode", "H.264 decode", "h264_decode"),
    ("codec_h264_encode", "H.264 encode", "h264_encode"),
    ("codec_hevc_decode", "HEVC decode", "hevc_decode"),
    ("codec_hevc_encode", "HEVC encode", "hevc_encode"),
    ("codec_av1_decode", "AV1 decode", "av1_decode"),
    ("codec_av1_encode", "AV1 encode", "av1_encode"),
)

PROBE_ROWS = (
    ("gfx_raster_mpix_s", "Raster throughput", "graphics_pipeline",
     "raster_mpix_s", "MPix/s", "relative"),
    ("gfx_shader_gflops", "Shader throughput", "graphics_pipeline",
     "shader_gflops", "GFLOP/s", "relative"),
    ("gfx_texture_filter_err", "Texture filtering max abs error",
     "graphics_pipeline", "texture_filter_max_abs_err", None, "relative"),
    ("gfx_isa_bytes", "Shader compiler ISA size", "graphics_pipeline",
     "isa_bytes", "B", "exact"),
    ("gfx_vgpr", "Shader compiler VGPR use", "graphics_pipeline",
     "vgpr", "VGPR", "exact"),
    ("gfx_spills", "Shader compiler spills", "graphics_pipeline",
     "spills", "spills", "exact"),
    ("frame_p50_ms", "Frame time p50", "frame_time",
     "steady.p50", "ms", "relative"),
    ("frame_p99_ms", "Frame time p99", "frame_time",
     "steady.p99", "ms", "relative"),
    ("frame_p99_9_ms", "Frame time p99.9", "frame_time",
     "steady.p99_9", "ms", "relative"),
    ("frame_compile_stutter_p99", "Shader-compile stutter p99 ratio",
     "frame_time", "stutter.shader_compile", None, "relative"),
    ("rt_primary_mrays_s", "Ray tracing primary", "ray_tracing",
     "primary.mrays_s", "MRay/s", "relative"),
    ("rt_shadow_mrays_s", "Ray tracing shadow", "ray_tracing",
     "shadow.mrays_s", "MRay/s", "relative"),
    ("rt_reflection_mrays_s", "Ray tracing reflection", "ray_tracing",
     "reflection.mrays_s", "MRay/s", "relative"),
    ("rt_path_mrays_s", "Ray tracing path", "ray_tracing",
     "path.mrays_s", "MRay/s", "relative"),
    ("codec_hevc_vmaf", "HEVC quality VMAF at fixed bitrate", "video_codec",
     "hevc.vmaf", "VMAF", "relative"),
    ("codec_av1_vmaf", "AV1 quality VMAF at fixed bitrate", "video_codec",
     "av1.vmaf", "VMAF", "relative"),
    ("codec_hevc_psnr", "HEVC quality PSNR at fixed bitrate", "video_codec",
     "hevc.psnr_db", "dB", "relative"),
    ("codec_av1_psnr", "AV1 quality PSNR at fixed bitrate", "video_codec",
     "av1.psnr_db", "dB", "relative"),
    ("fp64_probe_gflops", "FP64 kernel throughput", "fp64_math",
     "fp64_gflops", "GFLOP/s", "relative"),
    ("fp64_max_ulp", "FP64 max ULP vs binary64 reference", "fp64_math",
     "max_ulp", "ULP", "relative"),
    ("litmus_mp_forbidden", "Litmus MP forbidden outcomes", "memory_model",
     "mp.forbidden", "count", "exact"),
    ("litmus_sb_forbidden", "Litmus SB forbidden outcomes", "memory_model",
     "sb.forbidden", "count", "exact"),
    ("litmus_iriw_forbidden", "Litmus IRIW forbidden outcomes", "memory_model",
     "iriw.forbidden", "count", "exact"),
    ("atomic_add_match", "Atomic-add coherence match", "memory_model",
     "atomic.match", None, "presence"),
)

KEEP_IDS = frozenset({"igpu_clock"})
REPLACE_IDS = frozenset(
    [row[0] for row in CODEC_ROWS] + [row[0] for row in PROBE_ROWS]
)


def _dig(obj, dotted):
    cur = obj
    for part in str(dotted).split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def _is_fixture(rec):
    if not rec:
        return False
    if rec.get("fixture") is True:
        return True
    return "FIXTURE DATA" in str(rec.get("label") or "")


def _family_map(records, *, allow_fixture=False):
    out = {}
    if not records:
        return out
    if _is_fixture(records) and not allow_fixture:
        return out
    families = records.get("families") or records
    for name in FAMILIES:
        rec = families.get(name) if isinstance(families, dict) else None
        if not rec:
            continue
        if _is_fixture(rec) and not allow_fixture:
            continue
        out[name] = rec
    return out


def _metric_for(family_rec, key):
    if not family_rec or family_rec.get("status") != "ok":
        return None
    metrics = family_rec.get("metrics") or {}
    if family_rec.get("family") == "frame_time":
        if key.startswith("steady."):
            return _dig((metrics.get("percentiles") or {}).get("steady"),
                        key.split(".", 1)[1])
        if key.startswith("stutter."):
            return _dig(metrics.get("stutter_p99_ratio"), key.split(".", 1)[1])
    if family_rec.get("family") == "ray_tracing":
        scene, _, field = key.partition(".")
        return _dig((metrics.get("scenes") or {}).get(scene), field)
    if family_rec.get("family") == "video_codec":
        codec, _, field = key.partition(".")
        return _dig((metrics.get("quality") or {}).get(codec), field)
    if family_rec.get("family") == "fp64_math":
        if key == "max_ulp":
            return _dig(metrics.get("ulp"), "max_ulp")
        return metrics.get(key)
    if family_rec.get("family") == "memory_model":
        if key == "atomic.match":
            match = _dig(metrics.get("atomic_add"), "match")
            if match is True:
                return "yes"
            if match is False:
                return "no"
            return None
        test, _, field = key.partition(".")
        return _dig((metrics.get("tests") or {}).get(test), field)
    return metrics.get(key)


def _codec_measured(family_rec, codec_key):
    if not family_rec or family_rec.get("status") != "ok":
        return None
    row = ((family_rec.get("metrics") or {}).get("codecs") or {}).get(codec_key)
    if not row:
        return None
    return row.get("measured")


def _claimed(fields, name):
    field = (fields or {}).get(name) or {}
    if field.get("value") is None:
        return None
    return field.get("value")


def report_card_rows(spec, *, root=None, records=None, records_path=None,
                     allow_fixture=False):
    """Build Graphics / media rows from live records or leave UNVERIFIED."""
    spec = spec or {}
    fields = spec.get("fields") or {}
    sku_id = spec.get("sku_id") or sku_id_for_device(spec.get("arch"))
    if records is None:
        records = load_records(sku_id, root=root, path=records_path)
    live = _family_map(records, allow_fixture=allow_fixture)
    rows = []

    codec_fields = [c for c in CODEC_ROWS if c[0] in fields or sku_id != "ryzen-9-9900x3d"]
    if sku_id == "ryzen-9-9900x3d":
        codec_fields = [c for c in CODEC_ROWS if c[0] in fields]

    video = live.get("video_codec")
    for field, label, codec_key in codec_fields:
        measured = _codec_measured(video, codec_key)
        evidence = None
        boundary = {"source_record": None}
        note = UNMEASURED_NOTE
        if video and measured is not None:
            evidence = video.get("evidence") or records.get("source_record")
            boundary = video.get("boundary") or boundary
            note = (
                "Hardware-accelerated path from vainfo/ffmpeg VAAPI or "
                "Vulkan Video. Software codecs are not graded as hardware."
            )
            if (video.get("metrics") or {}).get("windows_amf"):
                note += " Windows AMF: noted, unmeasured on this Linux path."
        rows.append({
            "section": "graphics_media",
            "id": field,
            "label": label,
            "claimed_field": field,
            "claimed": _claimed(fields, field),
            "measured": measured,
            "unit": None,
            "compare": "presence",
            "kind": "codec",
            "evidence": evidence,
            "boundary": boundary,
            "note": note,
            "hold": False,
        })

    if sku_id == "ryzen-9-9900x3d":
        return rows

    for row_id, label, family, key, unit, compare in PROBE_ROWS:
        rec = live.get(family)
        measured = _metric_for(rec, key) if rec else None
        evidence = None
        boundary = {"source_record": None}
        note = UNMEASURED_NOTE
        kind = "gpu_probe"
        if rec and rec.get("status") == "wall" and measured is None:
            note = rec.get("wall_reason") or rec.get("note") or UNMEASURED_NOTE
            evidence = rec.get("evidence")
            boundary = rec.get("boundary") or boundary
        elif rec and measured is not None:
            evidence = rec.get("evidence") or (records or {}).get("source_record")
            boundary = rec.get("boundary") or boundary
            note = rec.get("note") or ""
            kind = rec.get("kind") or kind
            if rec.get("kind") == "kernel_microbench":
                note = (note + " " if note else "") + (
                    "kernel_microbench; not mixed with library GEMM or tok/s.")
        rows.append({
            "section": "graphics_media",
            "id": row_id,
            "label": label,
            "claimed_field": None,
            "claimed": None,
            "measured": measured,
            "unit": unit,
            "compare": compare,
            "kind": kind,
            "evidence": evidence,
            "boundary": boundary,
            "note": note,
            "hold": False,
        })
    return rows


def apply_report_card_rows(rows, spec, *, root=None, records=None,
                           records_path=None, grade_row=None,
                           allow_fixture=False):
    """Replace placeholder Graphics / media rows. Keep igpu_clock."""
    kept = []
    for row in rows:
        if row.get("section") != "graphics_media":
            kept.append(row)
            continue
        if row.get("id") in KEEP_IDS:
            kept.append(row)
            continue
        if row.get("id") in REPLACE_IDS:
            continue
        # Preserve rows another phase may have added.
        if str(row.get("note") or "").startswith("Placeholder:"):
            continue
        kept.append(row)
    built = []
    for raw in report_card_rows(
            spec, root=root, records=records, records_path=records_path,
            allow_fixture=allow_fixture):
        if grade_row is not None:
            built.append(grade_row(raw))
        else:
            built.append(raw)
    # Insert graphics rows after kept non-graphics, before exposure gaps
    # if those are already present; otherwise append.
    out = []
    inserted = False
    for row in kept:
        if not inserted and row.get("section") == "exposure_gaps":
            out.extend(built)
            inserted = True
        out.append(row)
    if not inserted:
        out.extend(built)
    return out
