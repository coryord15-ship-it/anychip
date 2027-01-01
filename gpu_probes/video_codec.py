"""Video encode/decode: claimed vs hardware-accelerated paths.

Linux: vainfo + ffmpeg VAAPI, and Vulkan Video when the tools list it.
Windows AMF is noted and left unmeasured on a Linux run. AV1/HEVC
quality at fixed bitrate uses VMAF/PSNR only when those filters ran.
Software decode/encode is never graded as hardware.
"""
from __future__ import annotations

import re

from gpu_probes.common import (
    LIVE_COMMANDS,
    boundary,
    ok_record,
    utc_date,
    wall_record,
)

FAMILY = "video_codec"
CODECS = (
    ("h264", "decode"),
    ("h264", "encode"),
    ("hevc", "decode"),
    ("hevc", "encode"),
    ("av1", "decode"),
    ("av1", "encode"),
)
VA_PROFILE = {
    "h264": ("VAProfileH264", "H264"),
    "hevc": ("VAProfileHEVC", "VAProfileH265", "HEVC"),
    "av1": ("VAProfileAV1", "AV1"),
}
VA_DECODE = ("VAEntrypointVLD", "VLD")
VA_ENCODE = ("VAEntrypointEncSlice", "VAEntrypointEncSliceLP",
             "EncSlice", "EncSliceLP")
FFMPEG_HW_DEC = {
    "h264": ("h264_vaapi", "h264_vulkan", "h264_qsv", "h264_amf"),
    "hevc": ("hevc_vaapi", "hevc_vulkan", "hevc_qsv", "hevc_amf"),
    "av1": ("av1_vaapi", "av1_vulkan", "av1_qsv", "av1_amf"),
}
FFMPEG_HW_ENC = {
    "h264": ("h264_vaapi", "h264_vulkan", "h264_qsv", "h264_amf"),
    "hevc": ("hevc_vaapi", "hevc_vulkan", "hevc_qsv", "hevc_amf"),
    "av1": ("av1_vaapi", "av1_vulkan", "av1_qsv", "av1_amf"),
}


def parse_vainfo(text):
    """Return {(codec, direction): True} for VAAPI entrypoints present."""
    found = {pair: False for pair in CODECS}
    blob = text or ""
    for line in blob.splitlines():
        upper = line.upper()
        for codec, tokens in VA_PROFILE.items():
            if not any(tok.upper() in upper for tok in tokens):
                continue
            if any(tok.upper() in upper for tok in VA_DECODE):
                found[(codec, "decode")] = True
            if any(tok.upper() in upper for tok in VA_ENCODE):
                found[(codec, "encode")] = True
    return found


def parse_ffmpeg_hwaccels(text):
    names = []
    started = False
    for line in (text or "").splitlines():
        stripped = line.strip()
        if stripped.lower().startswith("hardware acceleration"):
            started = True
            continue
        if not started:
            continue
        if not stripped:
            continue
        names.append(stripped.split()[0].lower())
    return names


def parse_ffmpeg_codec_list(text):
    names = set()
    for line in (text or "").splitlines():
        # ffmpeg lists codecs as " V..... h264_vaapi ..."
        match = re.search(r"\s([a-z0-9]+_(?:vaapi|vulkan|qsv|amf|nvenc|cuvid))\b",
                          line)
        if match:
            names.add(match.group(1))
        match = re.search(r"^\s*[D.][E.][V.][S.][D.][L.]\s+(\S+)", line)
        if match:
            names.add(match.group(1))
        parts = line.split()
        if len(parts) >= 2 and parts[0][:1] in "DVA.":
            names.add(parts[1])
    return names


def hardware_path(codec, direction, *, vainfo_map, ffmpeg_names, hwaccels):
    """True only when a hardware entrypoint or hw codec is listed."""
    va = bool((vainfo_map or {}).get((codec, direction)))
    table = FFMPEG_HW_DEC if direction == "decode" else FFMPEG_HW_ENC
    names = ffmpeg_names or set()
    ff = any(name in names for name in table[codec])
    accel = hwaccels or []
    linux_hw = any(a in accel for a in ("vaapi", "vulkan", "qsv"))
    return {
        "vaapi_entrypoint": va,
        "ffmpeg_hw_codec": ff,
        "hwaccel_listed": linux_hw,
        "hardware": bool(va),
        "amf_noted": "amf" in accel or any(n.endswith("_amf") for n in names),
    }


def parse_quality(payload):
    """VMAF/PSNR at fixed bitrate. Missing filter output stays None."""
    out = {}
    raw = (payload or {}).get("quality") or {}
    for codec in ("hevc", "av1"):
        row = raw.get(codec) or {}
        out[codec] = {
            "bitrate_kbps": row.get("bitrate_kbps"),
            "vmaf": row.get("vmaf"),
            "psnr_db": row.get("psnr_db"),
            "filter": row.get("filter"),
        }
    return out


def classify_codecs(payload):
    payload = payload or {}
    vainfo_map = parse_vainfo(payload.get("vainfo") or "")
    hwaccels = parse_ffmpeg_hwaccels(payload.get("ffmpeg_hwaccels") or "")
    decoders = parse_ffmpeg_codec_list(payload.get("ffmpeg_decoders") or "")
    encoders = parse_ffmpeg_codec_list(payload.get("ffmpeg_encoders") or "")
    rows = {}
    for codec, direction in CODECS:
        names = decoders if direction == "decode" else encoders
        path = hardware_path(
            codec, direction,
            vainfo_map=vainfo_map, ffmpeg_names=names, hwaccels=hwaccels)
        measured = None
        vainfo_text = (payload.get("vainfo") or "").strip()
        vainfo_ran = bool(vainfo_text) and "not available" not in vainfo_text.lower()
        if vainfo_ran:
            # Hardware only when vainfo lists the VAAPI entrypoint.
            # An ffmpeg *_vaapi name can be compiled in with no device.
            measured = "yes" if path["vaapi_entrypoint"] else "no"
        elif path["ffmpeg_hw_codec"] or path["hwaccel_listed"]:
            measured = None
        rows[f"{codec}_{direction}"] = {
            "measured": measured,
            "path": path,
            "software_only": measured == "no",
        }
    return {
        "codecs": rows,
        "hwaccels": hwaccels,
        "quality": parse_quality(payload),
        "windows_amf": "noted; not measured on this Linux probe path",
    }


def score_fixture(payload, *, sku_id=None, device=None):
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    classified = classify_codecs(payload)
    have_tool = bool(
        payload.get("vainfo") or payload.get("ffmpeg_hwaccels")
        or payload.get("ffmpeg_encoders") or payload.get("ffmpeg_decoders"))
    if payload.get("status") == "wall" or not have_tool:
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "no vainfo/ffmpeg codec listing",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
        )
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "codec-census",
        date=payload.get("date") or utc_date(),
        source_record=payload.get("source_record"),
    )
    return ok_record(
        FAMILY, classified,
        device=device or payload.get("device"),
        sku_id=sku_id or payload.get("sku_id"),
        fixture=fixture,
        kind="capability",
        evidence=payload.get("evidence") or payload.get("source_record"),
        note=payload.get("note") or (
            "Hardware path is VAAPI / Vulkan Video / QSV entrypoints. "
            "Software ffmpeg codecs are not graded as hardware. "
            "Windows AMF is noted and unmeasured on Linux."),
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def live_command():
    return LIVE_COMMANDS[FAMILY]
