"""Apple/Metal adapter for macOS.

Reads system_profiler, powermetrics, Metal feature sets, and MLX when
those tools exist. Identity reuses the Phase 13 Apple keys: hw.model,
chip brand, IORegistry GPU cores / ANE, and Metal GPU family.

CI is Linux. Fixture files drive the fake-fixture tests. A missing
tool or a non-Darwin host is a recorded wall. BLOCKED is not a status.
Fixture values are never copied onto a report card as measurements.
"""
from __future__ import annotations

import json
import os
import platform
import re
from pathlib import Path

from adapters.base import (
    Adapter,
    ok_result,
    run_cmd,
    wall_result,
    which,
)

FIXTURE_LABEL = "FIXTURE DATA - not a real measurement"


def _load_fixture(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not data.get("fixture"):
        raise ValueError(f"{path}: Metal fixture must set fixture=true")
    label = data.get("label") or ""
    if "FIXTURE DATA" not in label:
        raise ValueError(f"{path}: Metal fixture must be labelled FIXTURE DATA")
    return data


def parse_sysctl(text):
    """Parse `sysctl hw.model machdep.cpu.brand_string` style output."""
    out = {}
    for line in (text or "").splitlines():
        if ":" not in line and "=" not in line:
            continue
        sep = ":" if ":" in line else "="
        key, _, value = line.partition(sep)
        key = key.strip()
        value = value.strip()
        if key:
            out[key] = value
    return out


def parse_system_profiler_json(blob):
    """Extract hardware and display facts from system_profiler JSON."""
    if isinstance(blob, str):
        blob = json.loads(blob) if blob.strip() else {}
    blob = blob or {}
    hardware = (blob.get("SPHardwareDataType") or [{}])
    hardware = hardware[0] if hardware else {}
    displays = blob.get("SPDisplaysDataType") or []
    gpu = displays[0] if displays else {}
    chip = (
        hardware.get("chip_type")
        or hardware.get("cpu_type")
        or gpu.get("sppci_model")
        or gpu.get("_name")
    )
    metal = gpu.get("spdisplays_metal") or gpu.get("spdisplays_mtlgpufamilysupport")
    cores = gpu.get("sppci_cores") or gpu.get("spdisplays_gpu_core_count")
    try:
        cores = int(str(cores).split()[0]) if cores not in (None, "") else None
    except (TypeError, ValueError):
        cores = None
    memory = hardware.get("physical_memory") or hardware.get("memory")
    return {
        "hw_model": hardware.get("machine_model") or hardware.get("model_number"),
        "chip_brand": chip,
        "machine_name": hardware.get("machine_name"),
        "physical_memory": memory,
        "gpu_name": gpu.get("sppci_model") or gpu.get("_name") or chip,
        "metal_support": metal,
        "gpu_cores_profiler": cores,
        "vendor": "apple",
    }


def parse_ioreg(text):
    """Read GPU core count and ANE presence from IORegistry text."""
    text = text or ""
    cores = None
    m = re.search(r'"gpu-core-count"\s*=\s*(\d+)', text)
    if not m:
        m = re.search(r"gpu-core-count\s*=\s*(\d+)", text)
    if m:
        cores = int(m.group(1))
    ane = bool(re.search(
        r"AppleNeuralEngine|ane0|H11ANE|H12ANE|H13ANE|H14ANE|H15ANE|H16ANE",
        text, re.I))
    family = None
    fm = re.search(r'"gpu-family"\s*=\s*"?([A-Za-z0-9_]+)"?', text)
    if fm:
        family = fm.group(1)
    return {
        "ioreg_gpu_cores": cores,
        "ane_presence": ane,
        "metal_gpu_family_ioreg": family,
    }


def parse_metal_features(blob):
    """Normalize a Metal feature-set listing."""
    if isinstance(blob, str):
        text = blob.strip()
        if text.startswith("{") or text.startswith("["):
            blob = json.loads(text)
        else:
            families = re.findall(r"apple\d+|mac\d+|metal\d+", text, re.I)
            return {
                "metal_gpu_family": families[-1].lower() if families else None,
                "feature_sets": [f.lower() for f in families],
            }
    blob = blob or {}
    if isinstance(blob, list):
        families = [str(x).lower() for x in blob]
        return {
            "metal_gpu_family": families[-1] if families else None,
            "feature_sets": families,
        }
    family = blob.get("metal_gpu_family") or blob.get("gpu_family")
    sets = list(blob.get("feature_sets") or blob.get("families") or [])
    if family and family not in sets:
        sets.append(family)
    return {
        "metal_gpu_family": str(family).lower() if family else None,
        "feature_sets": [str(s).lower() for s in sets],
        "supports_fp16": blob.get("supports_fp16"),
        "supports_bf16": blob.get("supports_bf16"),
    }


def parse_powermetrics(text):
    """Parse a powermetrics sample. Missing sensors stay unset."""
    text = text or ""
    rec = {
        "cpu_power_mw": None,
        "gpu_power_mw": None,
        "ane_power_mw": None,
        "package_power_mw": None,
        "cpu_die_c": None,
        "gpu_die_c": None,
    }

    def _mw(label):
        m = re.search(rf"{label} Power:\s*([0-9.]+)\s*mW", text, re.I)
        return float(m.group(1)) if m else None

    rec["cpu_power_mw"] = _mw("CPU")
    rec["gpu_power_mw"] = _mw("GPU")
    rec["ane_power_mw"] = _mw("ANE")
    rec["package_power_mw"] = _mw("Combined") or _mw("Package")
    tm = re.search(r"CPU die temperature:\s*([0-9.]+)\s*C", text, re.I)
    if tm:
        rec["cpu_die_c"] = float(tm.group(1))
    gm = re.search(r"GPU die temperature:\s*([0-9.]+)\s*C", text, re.I)
    if gm:
        rec["gpu_die_c"] = float(gm.group(1))
    return rec


def parse_mlx(blob):
    if isinstance(blob, str):
        text = blob.strip()
        if text.startswith("{"):
            blob = json.loads(text)
        else:
            available = "gpu" in text.lower() or "mlx" in text.lower()
            return {"available": available, "device": "gpu" if available else None,
                    "raw": text[:200]}
    blob = blob or {}
    return {
        "available": bool(blob.get("available", blob.get("mlx"))),
        "device": blob.get("device"),
        "version": blob.get("version"),
    }


def apple_identity_keys(facts):
    """Phase 13 Apple keys. Values come from collectors, never guessed."""
    facts = facts or {}
    return {
        "hw_model": facts.get("hw_model"),
        "chip_brand": facts.get("chip_brand"),
        "ioreg_gpu_cores": facts.get("ioreg_gpu_cores"),
        "ane_presence": facts.get("ane_presence"),
        "metal_gpu_family": facts.get("metal_gpu_family"),
    }


class MetalAdapter(Adapter):
    """Apple/Metal GPU adapter. Live runs are the owner's macOS step."""

    name = "metal"
    vendor = "apple"
    implemented = True

    def __init__(self, fixtures=None):
        self.fixtures = fixtures or os.environ.get("ANYCHIP_METAL_FIXTURES")
        self._facts = None

    def _fixture(self):
        if not self.fixtures:
            return None
        return _load_fixture(self.fixtures)

    def collect_facts(self):
        if self._facts is not None:
            return self._facts
        fixture = self._fixture()
        walls = []
        facts = {
            "fixture": bool(fixture),
            "label": FIXTURE_LABEL if fixture else None,
            "platform": platform.system(),
        }
        if fixture:
            sysctl = parse_sysctl(fixture.get("sysctl_text") or "")
            if fixture.get("sysctl") and isinstance(fixture["sysctl"], dict):
                sysctl.update(fixture["sysctl"])
            profiler = parse_system_profiler_json(
                fixture.get("system_profiler") or {})
            ioreg = parse_ioreg(fixture.get("ioreg_text") or "")
            if fixture.get("ioreg") and isinstance(fixture["ioreg"], dict):
                ioreg.update({k: v for k, v in fixture["ioreg"].items()
                              if v is not None})
            metal = parse_metal_features(fixture.get("metal") or {})
            mlx = parse_mlx(fixture.get("mlx") or {})
            power = parse_powermetrics(fixture.get("powermetrics_text") or "")
            facts.update(sysctl)
            facts.update(profiler)
            facts.update(ioreg)
            facts.update(metal)
            facts["mlx"] = mlx
            facts["powermetrics"] = power
            facts["hw_model"] = (
                facts.get("hw.model") or facts.get("hw_model"))
            facts["chip_brand"] = (
                facts.get("machdep.cpu.brand_string")
                or facts.get("chip_brand"))
            facts["keys"] = apple_identity_keys(facts)
            facts["walls"] = walls
            self._facts = facts
            return facts

        if platform.system() != "Darwin":
            walls.append({
                "status": "wall",
                "reason": "Apple/Metal adapter live path requires macOS",
            })
            facts["walls"] = walls
            facts["keys"] = apple_identity_keys({})
            self._facts = facts
            return facts

        sysctl_txt = ""
        rc, out, err = run_cmd(["sysctl", "hw.model", "machdep.cpu.brand_string"])
        if rc == 0:
            sysctl_txt = out
        else:
            walls.append({"status": "wall",
                          "reason": f"sysctl rc={rc}: {(err or out)[:200]}"})
        sysctl = parse_sysctl(sysctl_txt)

        profiler = {}
        tool = which("system_profiler")
        if tool:
            rc, out, err = run_cmd(
                [tool, "SPHardwareDataType", "SPDisplaysDataType", "-json"],
                timeout=60)
            if rc == 0 and out.strip():
                try:
                    profiler = parse_system_profiler_json(out)
                except json.JSONDecodeError as exc:
                    walls.append({"status": "wall",
                                  "reason": f"system_profiler JSON: {exc}"})
            else:
                walls.append({"status": "wall",
                              "reason": f"system_profiler rc={rc}"})
        else:
            walls.append({"status": "wall",
                          "reason": "system_profiler not found"})

        ioreg = {}
        ioreg_bin = which("ioreg")
        if ioreg_bin:
            rc, out, err = run_cmd([ioreg_bin, "-l", "-w", "0"], timeout=60)
            if rc == 0:
                ioreg = parse_ioreg(out)
            else:
                walls.append({"status": "wall", "reason": f"ioreg rc={rc}"})
        else:
            walls.append({"status": "wall", "reason": "ioreg not found"})

        metal = {"metal_gpu_family": None, "feature_sets": []}
        # Metal GPU family needs a live Metal query; record a wall when
        # no helper is present rather than guessing appleN.
        helper = os.environ.get("ANYCHIP_METAL_FEATURE_HELPER")
        if helper and Path(helper).is_file():
            rc, out, err = run_cmd([helper], timeout=30)
            if rc == 0:
                metal = parse_metal_features(out)
            else:
                walls.append({"status": "wall",
                              "reason": f"Metal feature helper rc={rc}"})
        else:
            walls.append({
                "status": "wall",
                "reason": (
                    "Metal GPU family live query is the owner step; "
                    "set ANYCHIP_METAL_FEATURE_HELPER or pass a fixture"
                ),
            })

        mlx = {"available": False, "device": None}
        rc, out, err = run_cmd(
            ["python3", "-c",
             "import mlx.core as mx; print(mx.default_device())"],
            timeout=20)
        if rc == 0:
            mlx = parse_mlx({"available": True, "device": (out or "").strip()})
        else:
            walls.append({"status": "wall",
                          "reason": "MLX is not importable on this host"})

        power = parse_powermetrics("")
        pm = which("powermetrics")
        if pm:
            # A live sample needs root; a permission wall is a result.
            rc, out, err = run_cmd(
                [pm, "-n", "1", "-i", "200",
                 "--samplers", "cpu_power,gpu_power,ane_power,thermal"],
                timeout=15)
            if rc == 0:
                power = parse_powermetrics(out)
            else:
                walls.append({
                    "status": "wall",
                    "reason": (
                        f"powermetrics rc={rc}: {(err or out).strip()[:200]}"
                    ),
                })
        else:
            walls.append({"status": "wall", "reason": "powermetrics not found"})

        facts.update(sysctl)
        facts.update(profiler)
        facts.update(ioreg)
        facts.update(metal)
        facts["mlx"] = mlx
        facts["powermetrics"] = power
        facts["hw_model"] = sysctl.get("hw.model") or profiler.get("hw_model")
        facts["chip_brand"] = (
            sysctl.get("machdep.cpu.brand_string")
            or profiler.get("chip_brand"))
        facts["keys"] = apple_identity_keys(facts)
        facts["walls"] = walls
        self._facts = facts
        return facts

    def enumerate_devices(self):
        facts = self.collect_facts()
        walls = [self.adapter_wall(w["reason"], path=self.name)
                 for w in facts.get("walls") or []]
        devices = []
        present = bool(
            facts.get("hw_model") or facts.get("chip_brand")
            or facts.get("gpu_name") or facts.get("metal_gpu_family")
            or Path("/System/Library/Frameworks/Metal.framework").exists()
        )
        if present:
            devices.append({
                "id": "metal:0",
                "adapter": self.name,
                "vendor": self.vendor,
                "kind": "soc-unified",
                "index": 0,
                "arch": facts.get("metal_gpu_family") or "metal",
                "name": facts.get("chip_brand") or facts.get("gpu_name")
                or "Apple Silicon",
                "sku": facts.get("chip_brand"),
                "hw_model": facts.get("hw_model"),
                "memory_kind": "unified",
                "unified_memory": True,
                "soc_unified": True,
                "platform_path": "apple-silicon",
                "gpu_cores": facts.get("ioreg_gpu_cores")
                or facts.get("gpu_cores_profiler"),
                "ane_presence": facts.get("ane_presence"),
                "metal_gpu_family": facts.get("metal_gpu_family"),
                "apple_keys": facts.get("keys"),
            })
        elif not walls:
            walls.append(self.adapter_wall(
                "Apple Metal device not present on this host",
                path=self.name))
        evidence = (
            devices[0]["name"] if devices
            else (walls[0]["reason"] if walls else "no Apple Metal device")
        )
        extra = {"fixture": bool(facts.get("fixture"))}
        if facts.get("fixture"):
            extra["note"] = "fixture listing; not a live measurement"
        return ok_result(
            adapter=self.name, vendor=self.vendor,
            payload={
                "devices": devices,
                "walls": walls,
                "facts": {
                    "keys": facts.get("keys"),
                    "mlx": facts.get("mlx"),
                    "fixture": facts.get("fixture"),
                    "label": facts.get("label"),
                },
            },
            evidence=evidence,
            extra_boundary=extra,
        )

    def _device(self, device_id):
        listing = self.enumerate_devices()
        for dev in listing.get("devices") or []:
            if device_id in (dev.get("id"), dev.get("arch"), "0",
                             str(dev.get("index")), dev.get("name")):
                return dev, listing
        return None, listing

    def read_identity(self, device_id):
        dev, listing = self._device(device_id)
        facts = self.collect_facts()
        if dev is None:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="Apple Metal device not found", path=self.name,
                extra_boundary={"fixture": bool(facts.get("fixture"))},
            )
        ident = {
            "vendor": self.vendor,
            "arch": dev.get("arch"),
            "name": dev.get("name"),
            "sku": dev.get("sku"),
            "hw_model": facts.get("hw_model"),
            "chip_brand": facts.get("chip_brand"),
            "ioreg_gpu_cores": facts.get("ioreg_gpu_cores"),
            "ane_presence": facts.get("ane_presence"),
            "metal_gpu_family": facts.get("metal_gpu_family"),
            "apple_keys": facts.get("keys"),
            "memory_kind": "unified",
            "driver": None,
            "firmware": None,
        }
        extra = {"fixture": bool(facts.get("fixture"))}
        return ok_result(
            adapter=self.name, vendor=self.vendor, device=dev["id"],
            payload={"identity": ident, "fixture": facts.get("fixture")},
            evidence="Apple identity from Phase 13 keys"
            + (" (fixture)" if facts.get("fixture") else ""),
            extra_boundary=extra,
        )

    def read_sensors(self, device_id):
        dev, _listing = self._device(device_id)
        facts = self.collect_facts()
        if dev is None:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="Apple Metal device not found", path=self.name,
            )
        power = facts.get("powermetrics") or {}
        if facts.get("fixture"):
            # Fixture sensor slots stay labelled; they are not measurements.
            return ok_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                payload={
                    "sensors": power,
                    "fixture": True,
                    "label": FIXTURE_LABEL,
                    "verification": "UNVERIFIED",
                },
                evidence="powermetrics fixture slots; not a live measurement",
                extra_boundary={"fixture": True},
            )
        if all(power.get(k) is None for k in (
                "cpu_power_mw", "gpu_power_mw", "ane_power_mw",
                "package_power_mw")):
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason="powermetrics recorded no sensor values",
                path="powermetrics",
            )
        return ok_result(
            adapter=self.name, vendor=self.vendor, device=dev["id"],
            payload={"sensors": power, "verification": "UNVERIFIED"},
            evidence="powermetrics sample",
        )

    def compile_and_run_probe(self, device_id, probe=None):
        dev, _listing = self._device(device_id)
        facts = self.collect_facts()
        if facts.get("fixture"):
            return wall_result(
                adapter=self.name, vendor=self.vendor,
                device=(dev or {}).get("id") or device_id,
                reason=(
                    "fixture path does not compile or run a Metal probe; "
                    "live MLX/Metal run is the owner step"
                ),
                path="fixture",
                extra_boundary={"fixture": True},
            )
        if platform.system() != "Darwin":
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="Metal probe requires macOS", path=self.name,
            )
        mlx = facts.get("mlx") or {}
        if not mlx.get("available"):
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="MLX is not available; Metal probe is a recorded wall",
                path="mlx",
            )
        return wall_result(
            adapter=self.name, vendor=self.vendor, device=device_id,
            reason=(
                "live Metal/MLX probe execution is the owner step; "
                "this tree records no invented timings"
            ),
            path="mlx",
        )

    def list_isa(self, device_id):
        dev, _listing = self._device(device_id)
        facts = self.collect_facts()
        if dev is None:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="Apple Metal device not found", path=self.name,
            )
        isa = list(facts.get("feature_sets") or [])
        family = facts.get("metal_gpu_family")
        if family and family not in isa:
            isa.append(family)
        if not isa:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason="Metal feature sets unread", path=self.name,
                extra_boundary={"fixture": bool(facts.get("fixture"))},
            )
        return ok_result(
            adapter=self.name, vendor=self.vendor, device=dev["id"],
            payload={
                "isa": isa,
                "arch": family or dev.get("arch"),
                "fixture": bool(facts.get("fixture")),
            },
            evidence="Metal feature sets"
            + (" from fixture" if facts.get("fixture") else ""),
            extra_boundary={"fixture": bool(facts.get("fixture"))},
        )
