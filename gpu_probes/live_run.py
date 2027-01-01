"""Live GPU probe runner for the owner's RX 9070 XT.

On a machine without the GPU or the named tools, each family writes a
wall record with the verbatim reason. Numbers are never invented.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from adapters.vulkan import VulkanAdapter, parse_vulkaninfo_summary
from gpu_probes.common import (
    FAMILIES,
    LIVE_COMMANDS,
    boundary,
    load_records,
    repo_root,
    run_cmd,
    sku_id_for_device,
    utc_date,
    wall_record,
    which,
    write_json,
)
from gpu_probes import fp64_math
from gpu_probes import frame_time
from gpu_probes import graphics_pipeline
from gpu_probes import memory_model
from gpu_probes import ray_tracing
from gpu_probes import video_codec

SCORERS = {
    "graphics_pipeline": graphics_pipeline.score_fixture,
    "frame_time": frame_time.score_fixture,
    "ray_tracing": ray_tracing.score_fixture,
    "video_codec": video_codec.score_fixture,
    "fp64_math": fp64_math.score_fixture,
    "memory_model": memory_model.score_fixture,
}

HERE = Path(__file__).resolve().parent
LIVE_DIR = HERE / "live"


def _vulkan_identity(device):
    adapter = VulkanAdapter()
    listing = adapter.enumerate_devices()
    devices = listing.get("devices") or []
    walls = listing.get("walls") or []
    chosen = None
    needle = str(device or "").lower()
    for dev in devices:
        blob = " ".join(str(dev.get(k) or "") for k in (
            "id", "arch", "name", "sku")).lower()
        if needle and needle in blob:
            chosen = dev
            break
        if "9070" in blob and needle in ("gfx1201", "rx-9070-xt", "9070xt"):
            chosen = dev
            break
    if chosen is None and devices and not needle:
        chosen = devices[0]
    return adapter, listing, chosen, walls


def _vulkaninfo_text():
    tool = which("vulkaninfo")
    if not tool:
        return None, "vulkaninfo not available"
    rc, out, err = run_cmd([tool], timeout=90)
    text = out or err
    if rc != 0 and "GPU" not in (text or "") and "Vulkan" not in (text or ""):
        return None, f"vulkaninfo rc={rc}: {(err or out).strip()[:240]}"
    return text, None


def _boundary_from_device(dev, shape):
    return boundary(
        device=(dev or {}).get("name") or (dev or {}).get("arch"),
        driver=(dev or {}).get("driver_version"),
        rocm=None,
        clang=None,
        shape=shape,
        date=utc_date(),
    )


def live_graphics_pipeline(device, sku_id):
    adapter, listing, dev, walls = _vulkan_identity(device)
    if dev is None:
        reason = (walls[0]["reason"] if walls
                  else "Vulkan adapter listed no matching device")
        return wall_record(
            "graphics_pipeline", reason, device=device, sku_id=sku_id)
    ident = adapter.read_identity(dev["id"])
    compiled = adapter.compile_and_run_probe(dev["id"])
    text, err = _vulkaninfo_text()
    payload = {
        "vulkaninfo": text or "",
        "device": dev.get("name") or device,
        "driver": dev.get("driver_version"),
        "sku_id": sku_id,
        "boundary": _boundary_from_device(dev, "offscreen-rgba8"),
        "evidence": "vulkaninfo + adapters.vulkan",
        "note": (
            "Vulkan adapter identity recorded. Throughput / ISA fields "
            "need the live probe binary gpu_probes/live/vk_graphics_probe."
        ),
    }
    binary = which("vk_graphics_probe") or str(LIVE_DIR / "vk_graphics_probe")
    stats_text = ""
    if os.path.isfile(binary) and os.access(binary, os.X_OK):
        env = os.environ.copy()
        env["RADV_DEBUG"] = "shaderstats"
        rc, out, err_run = run_cmd([binary, "--device", str(dev.get("index", 0))],
                                   timeout=120, env=env)
        stats_text = (out or "") + "\n" + (err_run or "")
        payload["shader_stats"] = stats_text
        try:
            payload["throughput"] = json.loads(out)
        except (json.JSONDecodeError, TypeError):
            payload["throughput"] = {}
        if rc != 0 and not payload.get("throughput"):
            payload["status"] = "wall"
            payload["wall_reason"] = (
                f"vk_graphics_probe rc={rc}: {(err_run or out).strip()[:240]}")
    else:
        # Capability census from vulkaninfo is still a result; throughput
        # stays unmeasured rather than guessed.
        payload["shader_stats"] = ""
        payload["throughput"] = {}
        if not text:
            payload["status"] = "wall"
            payload["wall_reason"] = err or "vulkaninfo produced no text"
    rec = graphics_pipeline.score_fixture(payload, sku_id=sku_id, device=device)
    rec["vulkan_identity"] = ident
    rec["shader_compile"] = compiled
    rec["live_command"] = LIVE_COMMANDS["graphics_pipeline"]
    rec["host_probe"] = {
        "binary": binary if os.path.isfile(str(binary)) else None,
        "compile": (
            "gcc -O2 -I/usr/include gpu_probes/live/vk_graphics_probe.c "
            "-lvulkan -o gpu_probes/live/vk_graphics_probe"
        ),
        "radv_stats": "RADV_DEBUG=shaderstats ./gpu_probes/live/vk_graphics_probe",
    }
    return rec


def live_frame_time(device, sku_id):
    adapter, listing, dev, walls = _vulkan_identity(device)
    if dev is None:
        reason = (walls[0]["reason"] if walls
                  else "Vulkan adapter listed no matching device")
        return wall_record("frame_time", reason, device=device, sku_id=sku_id)
    binary = which("vk_frame_time") or str(LIVE_DIR / "vk_frame_time")
    if not (os.path.isfile(binary) and os.access(binary, os.X_OK)):
        rec = wall_record(
            "frame_time",
            "vk_frame_time binary not built; compile "
            "gpu_probes/live/vk_frame_time.c with -lvulkan",
            device=dev.get("name") or device, sku_id=sku_id)
        rec["boundary"] = _boundary_from_device(dev, "present-loop")
        rec["live_command"] = LIVE_COMMANDS["frame_time"]
        rec["host_probe"] = {
            "compile": (
                "gcc -O2 gpu_probes/live/vk_frame_time.c -lvulkan "
                "-o gpu_probes/live/vk_frame_time"
            ),
        }
        return rec
    rc, out, err = run_cmd([binary, "--device", str(dev.get("index", 0))],
                           timeout=180)
    try:
        payload = json.loads(out)
    except json.JSONDecodeError:
        return wall_record(
            "frame_time",
            f"vk_frame_time rc={rc}: {(err or out).strip()[:240]}",
            device=dev.get("name") or device, sku_id=sku_id)
    payload["boundary"] = _boundary_from_device(dev, "present-loop")
    payload["device"] = dev.get("name")
    payload["driver"] = dev.get("driver_version")
    payload["evidence"] = "gpu_probes/live/vk_frame_time"
    return frame_time.score_fixture(payload, sku_id=sku_id, device=device)


def live_ray_tracing(device, sku_id):
    adapter, listing, dev, walls = _vulkan_identity(device)
    if dev is None:
        reason = (walls[0]["reason"] if walls
                  else "Vulkan adapter listed no matching device")
        return wall_record("ray_tracing", reason, device=device, sku_id=sku_id)
    text, err = _vulkaninfo_text()
    binary = which("vk_ray_tracing") or str(LIVE_DIR / "vk_ray_tracing")
    payload = {
        "vulkaninfo": text or "",
        "device": dev.get("name") or device,
        "driver": dev.get("driver_version"),
        "boundary": _boundary_from_device(dev, "rt-scenes"),
        "evidence": "vulkaninfo + gpu_probes/live/vk_ray_tracing",
    }
    if os.path.isfile(binary) and os.access(binary, os.X_OK):
        rc, out, err_run = run_cmd(
            [binary, "--device", str(dev.get("index", 0))], timeout=180)
        try:
            dumped = json.loads(out)
            payload["scenes"] = dumped.get("scenes") or dumped
        except json.JSONDecodeError:
            payload["status"] = "wall"
            payload["wall_reason"] = (
                f"vk_ray_tracing rc={rc}: {(err_run or out).strip()[:240]}")
    else:
        features = ray_tracing.parse_rt_features(text or "")
        if not any(v is True for v in features.values()):
            payload["status"] = "wall"
            payload["wall_reason"] = (
                err or "VK_KHR_ray_tracing_pipeline not listed and "
                "vk_ray_tracing binary not built")
        else:
            payload["scenes"] = {}
            payload["note"] = (
                "Ray-tracing features listed by vulkaninfo. Throughput "
                "by scene type needs gpu_probes/live/vk_ray_tracing."
            )
    rec = ray_tracing.score_fixture(payload, sku_id=sku_id, device=device)
    rec["live_command"] = LIVE_COMMANDS["ray_tracing"]
    rec["host_probe"] = {
        "compile": (
            "gcc -O2 gpu_probes/live/vk_ray_tracing.c -lvulkan "
            "-o gpu_probes/live/vk_ray_tracing"
        ),
    }
    return rec


def live_video_codec(device, sku_id):
    payload = {
        "device": device,
        "sku_id": sku_id,
        "date": utc_date(),
        "shape": "codec-census",
        "evidence": "vainfo + ffmpeg -hwaccels/-encoders/-decoders",
    }
    vainfo = which("vainfo")
    if vainfo:
        rc, out, err = run_cmd([vainfo], timeout=30)
        payload["vainfo"] = out or err
        payload["vainfo_rc"] = rc
    else:
        payload["vainfo"] = ""
        payload["vainfo_wall"] = "vainfo not available"
    ffmpeg = which("ffmpeg")
    if ffmpeg:
        _, hw, _ = run_cmd([ffmpeg, "-hide_banner", "-hwaccels"], timeout=30)
        _, enc, _ = run_cmd([ffmpeg, "-hide_banner", "-encoders"], timeout=30)
        _, dec, _ = run_cmd([ffmpeg, "-hide_banner", "-decoders"], timeout=30)
        payload["ffmpeg_hwaccels"] = hw
        payload["ffmpeg_encoders"] = enc
        payload["ffmpeg_decoders"] = dec
    else:
        payload["ffmpeg_hwaccels"] = ""
        payload["ffmpeg_wall"] = "ffmpeg not available"
    if not payload.get("vainfo") and not payload.get("ffmpeg_encoders"):
        return wall_record(
            "video_codec",
            payload.get("vainfo_wall") or payload.get("ffmpeg_wall")
            or "no vainfo/ffmpeg",
            device=device, sku_id=sku_id)
    # Quality needs a real encode. Without a hardware encode path the
    # VMAF/PSNR fields stay null (UNVERIFIED), never guessed.
    rec = video_codec.score_fixture(payload, sku_id=sku_id, device=device)
    rec["live_command"] = LIVE_COMMANDS["video_codec"]
    rec["quality_commands"] = {
        "hevc": (
            "ffmpeg -vaapi_device /dev/dri/renderD128 -f lavfi -i "
            "testsrc=size=1920x1080:rate=30:duration=2 -vf "
            "'format=nv12,hwupload' -c:v hevc_vaapi -b:v 8M /tmp/hevc8m.mp4"
        ),
        "av1": (
            "ffmpeg -vaapi_device /dev/dri/renderD128 -f lavfi -i "
            "testsrc=size=1920x1080:rate=30:duration=2 -vf "
            "'format=nv12,hwupload' -c:v av1_vaapi -b:v 8M /tmp/av18m.mp4"
        ),
        "vmaf": (
            "ffmpeg -i /tmp/hevc8m.mp4 -i /tmp/ref.yuv -lavfi libvmaf -f null -"
        ),
        "psnr": (
            "ffmpeg -i /tmp/hevc8m.mp4 -i /tmp/ref.yuv -lavfi psnr -f null -"
        ),
        "windows_amf": (
            "Windows AMF path (not this Linux probe): ffmpeg -c:v h264_amf / "
            "hevc_amf / av1_amf"
        ),
    }
    rec["boundary"] = rec.get("boundary") or boundary(
        device=device, date=utc_date(), shape="codec-census")
    return rec


def _run_hip_probe(source_name, binary_name, arch):
    src = LIVE_DIR / source_name
    binary = LIVE_DIR / binary_name
    hipcc = which("hipcc")
    if binary.is_file() and os.access(binary, os.X_OK):
        rc, out, err = run_cmd([str(binary)], timeout=180)
        return rc, out, err, str(binary)
    if not hipcc:
        return 127, "", "hipcc not available", None
    if not src.is_file():
        return 127, "", f"{src} missing", None
    rc, out, err = run_cmd(
        [hipcc, f"--offload-arch={arch}", str(src), "-o", str(binary)],
        timeout=180)
    if rc != 0:
        return rc, out, err, None
    rc, out, err = run_cmd([str(binary)], timeout=180)
    return rc, out, err, str(binary)


def live_fp64_math(device, sku_id):
    arch = "gfx1201" if sku_id == "rx-9070-xt" else (
        "gfx1010" if sku_id == "rx-5700-xt" else "gfx1201")
    rc, out, err, binary = _run_hip_probe("fp64_math.hip", "fp64_math", arch)
    if rc != 0 or not out:
        return wall_record(
            "fp64_math",
            (err or out or "fp64_math probe did not run").strip()[:300],
            device=device, sku_id=sku_id)
    try:
        payload = json.loads(out)
    except json.JSONDecodeError:
        return wall_record(
            "fp64_math",
            f"fp64_math output was not JSON: {(err or out).strip()[:240]}",
            device=device, sku_id=sku_id)
    payload["evidence"] = binary or "gpu_probes/live/fp64_math.hip"
    payload["device"] = device
    return fp64_math.score_fixture(payload, sku_id=sku_id, device=device)


def live_memory_model(device, sku_id):
    arch = "gfx1201" if sku_id == "rx-9070-xt" else (
        "gfx1010" if sku_id == "rx-5700-xt" else "gfx1201")
    rc, out, err, binary = _run_hip_probe(
        "memory_litmus.hip", "memory_litmus", arch)
    if rc != 0 or not out:
        return wall_record(
            "memory_model",
            (err or out or "memory_litmus probe did not run").strip()[:300],
            device=device, sku_id=sku_id)
    try:
        payload = json.loads(out)
    except json.JSONDecodeError:
        return wall_record(
            "memory_model",
            f"memory_litmus output was not JSON: {(err or out).strip()[:240]}",
            device=device, sku_id=sku_id)
    payload["evidence"] = binary or "gpu_probes/live/memory_litmus.hip"
    payload["device"] = device
    return memory_model.score_fixture(payload, sku_id=sku_id, device=device)


LIVE_FNS = {
    "graphics_pipeline": live_graphics_pipeline,
    "frame_time": live_frame_time,
    "ray_tracing": live_ray_tracing,
    "video_codec": live_video_codec,
    "fp64_math": live_fp64_math,
    "memory_model": live_memory_model,
}


def run_live(family, *, device="gfx1201", out_dir=None):
    sku_id = sku_id_for_device(device)
    families = FAMILIES if family in (None, "all") else (family,)
    bundle = {
        "schema": 1,
        "sku_id": sku_id,
        "device": device,
        "fixture": False,
        "label": None,
        "date": utc_date(),
        "source_record": None,
        "families": {},
        "live_commands": dict(LIVE_COMMANDS),
    }
    for name in families:
        if name not in LIVE_FNS:
            raise KeyError(name)
        bundle["families"][name] = LIVE_FNS[name](device, sku_id)
    if out_dir:
        path = Path(out_dir)
        if path.suffix == ".json":
            dest = path
        else:
            dest = path / f"{sku_id}.json"
        existing = load_records(sku_id, path=dest) if dest.is_file() else None
        if existing and not existing.get("fixture"):
            merged = dict(existing.get("families") or {})
            merged.update(bundle["families"])
            bundle["families"] = merged
        bundle["source_record"] = str(dest)
        write_json(dest, bundle)
        bundle["written"] = str(dest)
    return bundle
