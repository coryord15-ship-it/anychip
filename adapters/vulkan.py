"""Vulkan adapter: cross-vendor baseline.

Live enumeration uses vulkaninfo when it is present. Capability facts
recorded in VULKAN-LANE.md are attached only as a labeled prior record,
never as a live measurement from this run.
"""
from __future__ import annotations

import json
import os
import re
import tempfile

from adapters.base import (
    Adapter,
    ok_result,
    read_text,
    run_cmd,
    wall_result,
    which,
)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
LANE_JSON = os.path.join(REPO, "vulkan-lane.json")
LANE_MD = os.path.join(REPO, "VULKAN-LANE.md")


def load_lane_record():
    """Recorded Dec 14 2026 Vulkan lane facts, or None if the file is gone."""
    text = read_text(LANE_JSON)
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def parse_vulkaninfo_summary(text):
    """Parse `vulkaninfo --summary` GPU blocks into device dicts."""
    devices = []
    if not text:
        return devices
    blocks = re.split(r"\nGPU(\d+):\n", text)
    # split keeps the index: ['preamble', '0', 'body', '1', 'body', ...]
    if len(blocks) >= 3:
        for i in range(1, len(blocks), 2):
            idx = int(blocks[i])
            body = blocks[i + 1] if i + 1 < len(blocks) else ""
            devices.append(_device_from_summary_body(idx, body))
        return [d for d in devices if d.get("name") or d.get("vendor_id")]
    # Fallback: deviceName lines
    for i, m in enumerate(re.finditer(r"deviceName\s*=\s*(.+)", text)):
        devices.append({
            "index": i,
            "name": m.group(1).strip(),
            "vendor_id": None,
            "device_id": None,
            "api_version": None,
            "driver_version": None,
            "device_type": None,
        })
    return devices


def _kv(body, key):
    m = re.search(rf"{re.escape(key)}\s*=\s*(.+)", body)
    return m.group(1).strip() if m else None


def _device_from_summary_body(index, body):
    vendor_id = _kv(body, "vendorID")
    vendor = None
    if vendor_id:
        vid = vendor_id.lower()
        if vid in ("0x1002", "4098"):
            vendor = "amd"
        elif vid in ("0x10de", "4318"):
            vendor = "nvidia"
        elif vid in ("0x8086", "32902"):
            vendor = "intel"
    name = _kv(body, "deviceName")
    arch = None
    if name:
        m = re.search(r"gfx\d+", name, re.I)
        if m:
            arch = m.group(0).lower()
        elif "9070" in name:
            arch = "gfx1201"
        elif "5700" in name:
            arch = "gfx1010"
    return {
        "index": index,
        "name": name,
        "vendor_id": vendor_id,
        "vendor": vendor,
        "device_id": _kv(body, "deviceID"),
        "api_version": _kv(body, "apiVersion"),
        "driver_version": _kv(body, "driverVersion"),
        "device_type": _kv(body, "deviceType"),
        "arch": arch,
    }


def _arch_from_lane(name, lane):
    if not lane or not name:
        return None
    devices = lane.get("devices") or {}
    for arch, rec in devices.items():
        card = (rec or {}).get("card") or ""
        if card and card.split(",")[0].strip() in name:
            return arch
        if arch in name:
            return arch
    if "9070" in name:
        return "gfx1201"
    if "5700" in name:
        return "gfx1010"
    return None


class VulkanAdapter(Adapter):
    name = "vulkan"
    vendor = None  # cross-vendor

    def _vulkaninfo(self):
        return which("vulkaninfo")

    def enumerate_devices(self):
        tool = self._vulkaninfo()
        lane = load_lane_record()
        walls = []
        devices = []
        extra = {"vulkan_lane_record": bool(lane),
                 "vulkan_lane_md": os.path.isfile(LANE_MD)}
        if not tool:
            walls.append(self.adapter_wall(
                "vulkaninfo not available", path="vulkaninfo"))
        else:
            rc, out, err = run_cmd([tool, "--summary"], timeout=60)
            text = out or err
            if rc != 0 and "GPU" not in text:
                walls.append(self.adapter_wall(
                    f"vulkaninfo rc={rc}: {(err or out).strip()[:200]}",
                    path=tool))
            else:
                parsed = parse_vulkaninfo_summary(text)
                api = None
                for i, raw in enumerate(parsed):
                    arch = raw.get("arch") or _arch_from_lane(raw.get("name"), lane)
                    api = raw.get("api_version") or api
                    devices.append({
                        "id": f"vulkan:{raw.get('index', i)}",
                        "adapter": self.name,
                        "vendor": raw.get("vendor"),
                        "kind": "gpu",
                        "index": raw.get("index", i),
                        "arch": arch,
                        "name": raw.get("name"),
                        "sku": raw.get("name"),
                        "api_version": raw.get("api_version"),
                        "driver_version": raw.get("driver_version"),
                        "vendor_id": raw.get("vendor_id"),
                        "device_type": raw.get("device_type"),
                    })
                    dtype = (raw.get("device_type") or "").lower()
                    if "integrated" in dtype:
                        devices[-1]["memory_kind"] = "shared"
                extra["vulkan"] = api
        if not devices and not walls:
            walls.append(self.adapter_wall(
                "vulkaninfo listed no devices", path="vulkaninfo"))
        evidence = (
            ", ".join(d.get("name") or d["id"] for d in devices)
            if devices else (walls[0]["reason"] if walls else "no devices")
        )
        rec = ok_result(
            adapter=self.name, vendor=self.vendor,
            payload={"devices": devices, "walls": walls},
            evidence=evidence, extra_boundary=extra,
        )
        if lane:
            rec["recorded_lane"] = {
                "source": "vulkan-lane.json / VULKAN-LANE.md",
                "measured": lane.get("measured"),
                "note": "prior recorded lane facts; not a live probe of this run",
            }
        return rec

    def _resolve(self, device_id):
        listing = self.enumerate_devices()
        for dev in listing.get("devices") or []:
            if device_id in (dev.get("id"), dev.get("arch"),
                             str(dev.get("index")), dev.get("name")):
                return dev, listing
        return None, listing

    def read_identity(self, device_id):
        dev, listing = self._resolve(device_id)
        extra = {"vulkan": (dev or {}).get("api_version"),
                 "driver": (dev or {}).get("driver_version")}
        if dev is None:
            reason = "device not enumerated by Vulkan adapter"
            if listing.get("walls"):
                reason = listing["walls"][0]["reason"]
            return wall_result(
                adapter=self.name, vendor=None, device=device_id,
                reason=reason, path="vulkaninfo", extra_boundary=extra,
            )
        return ok_result(
            adapter=self.name, vendor=dev.get("vendor"), device=dev["id"],
            payload={
                "identity": {
                    "vendor": dev.get("vendor"),
                    "arch": dev.get("arch"),
                    "sku": dev.get("sku"),
                    "name": dev.get("name"),
                    "firmware": None,
                    "driver": dev.get("driver_version"),
                    "vulkan": dev.get("api_version"),
                    "vendor_id": dev.get("vendor_id"),
                },
            },
            evidence="identity from vulkaninfo --summary",
            extra_boundary=extra,
        )

    def read_sensors(self, device_id):
        dev, listing = self._resolve(device_id)
        if dev is None:
            reason = "device not enumerated by Vulkan adapter"
            if listing.get("walls"):
                reason = listing["walls"][0]["reason"]
            return wall_result(
                adapter=self.name, vendor=None, device=device_id,
                reason=reason, path="vulkaninfo",
            )
        # Vulkan itself does not expose clocks/power/temps. AMD cards can
        # still be read through the ROCm sensor reader when that stack is
        # present; otherwise this is a wall.
        if dev.get("vendor") == "amd":
            try:
                from adapters.rocm import RocmAdapter
                rocm = RocmAdapter()
                # Match by arch when possible.
                target = dev.get("arch") or device_id
                sensors = rocm.read_sensors(target)
                if sensors.get("status") == "ok":
                    sensors = dict(sensors)
                    sensors["adapter"] = self.name
                    sensors["evidence"] = (
                        "Vulkan has no sensor API; clocks/power/temps "
                        "read through the ROCm adapter"
                    )
                    return sensors
            except Exception:
                pass
        return wall_result(
            adapter=self.name, vendor=dev.get("vendor"), device=dev["id"],
            reason="Vulkan exposes no clock/power/temp sensors on this path",
            path="vulkan-sensors",
        )

    def compile_and_run_probe(self, device_id, probe=None):
        dev, listing = self._resolve(device_id)
        if dev is None:
            reason = "device not enumerated by Vulkan adapter"
            if listing.get("walls"):
                reason = listing["walls"][0]["reason"]
            return wall_result(
                adapter=self.name, vendor=None, device=device_id,
                reason=reason, path="vulkaninfo",
            )
        glslang = which("glslangValidator") or which("glslang")
        if not glslang:
            return wall_result(
                adapter=self.name, vendor=dev.get("vendor"), device=dev["id"],
                reason="no Vulkan shader compiler (glslangValidator) on PATH",
                path="glslangValidator",
            )
        source = probe or """#version 450
void main() {}
"""
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "probe.comp")
            spv = os.path.join(tmp, "probe.spv")
            with open(src, "w", encoding="utf-8") as fh:
                fh.write(source)
            rc, out, err = run_cmd(
                [glslang, "-V", src, "-o", spv], timeout=60)
            if rc != 0:
                return wall_result(
                    adapter=self.name, vendor=dev.get("vendor"),
                    device=dev["id"],
                    reason=f"shader compile failed rc={rc}: {(err or out)[:240]}",
                    path=glslang,
                )
            compiled = os.path.isfile(spv)
        # Running a compute shader needs a loader + ICD and a small host
        # binary; Phase 1 records compile success and walls the run when
        # no host runner is present.
        return ok_result(
            adapter=self.name, vendor=dev.get("vendor"), device=dev["id"],
            payload={"probe": {
                "compiled": compiled,
                "ran": False,
                "run_wall": "no Vulkan host runner bound in Phase 1",
            }},
            evidence="shader compiled; run path is a recorded wall",
        )

    def list_isa(self, device_id):
        dev, listing = self._resolve(device_id)
        if dev is None:
            reason = "device not enumerated by Vulkan adapter"
            if listing.get("walls"):
                reason = listing["walls"][0]["reason"]
            return wall_result(
                adapter=self.name, vendor=None, device=device_id,
                reason=reason, path="vulkaninfo",
            )
        tool = self._vulkaninfo()
        features = []
        if tool:
            rc, out, err = run_cmd([tool], timeout=90)
            text = out or ""
            # Keep a bounded set of capability lines; do not invent.
            for line in text.splitlines():
                s = line.strip()
                if any(tok in s for tok in (
                    "shaderFloat16", "shaderInt8", "shaderInt16",
                    "shaderInt64", "VK_KHR_shader_float16",
                    "VK_KHR_cooperative_matrix",
                    "VK_KHR_shader_bfloat16",
                    "VK_KHR_shader_integer_dot_product",
                )):
                    features.append(s)
                    if len(features) >= 40:
                        break
        recorded = None
        lane = load_lane_record()
        arch = dev.get("arch")
        if lane and arch and arch in (lane.get("devices") or {}):
            recorded = {
                "source": "vulkan-lane.json",
                "measured": lane.get("measured"),
                "backend_probe": lane["devices"][arch].get("backend_probe"),
                "note": "prior recorded probe; not remeasured this run",
            }
        if not features and not recorded:
            return wall_result(
                adapter=self.name, vendor=dev.get("vendor"), device=dev["id"],
                reason="no Vulkan ISA/feature listing available",
                path="vulkaninfo",
            )
        return ok_result(
            adapter=self.name, vendor=dev.get("vendor"), device=dev["id"],
            payload={"isa": features, "recorded_lane_probe": recorded,
                     "arch": arch},
            evidence="Vulkan features from vulkaninfo and/or the lane record",
        )
