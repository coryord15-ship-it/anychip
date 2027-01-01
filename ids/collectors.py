"""Identity-key collectors.

Linux and Windows collectors exist now. Apple collectors parse
fixture output in CI and, on Darwin, read sysctl / system_profiler /
ioreg. Android and device-tree collectors parse fixture output.
"""
from __future__ import annotations

import json
import platform
from pathlib import Path


def _load_fixture(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not data.get("fixture"):
        raise ValueError(f"{path}: collector fixture must set fixture=true")
    label = data.get("label") or ""
    if "FIXTURE DATA" not in label:
        raise ValueError(f"{path}: collector fixture must be labelled FIXTURE DATA")
    return data


def collect_linux(*, fixtures=None, sysfs_pci="/sys/bus/pci/devices"):
    if fixtures:
        data = _load_fixture(fixtures)
        return {
            "platform": "linux",
            "collector": "linux_pci",
            "stub": False,
            "keys": data.get("keys") or [],
            "fixture": True,
            "label": data.get("label"),
        }
    keys = []
    root = Path(sysfs_pci)
    if root.is_dir():
        for path in sorted(root.iterdir()):
            vendor = (path / "vendor").read_text(encoding="utf-8").strip() if (path / "vendor").is_file() else None
            device = (path / "device").read_text(encoding="utf-8").strip() if (path / "device").is_file() else None
            if vendor and device:
                keys.append({
                    "key_type": "pci_id",
                    "pci": path.name,
                    "pci_id": f"{vendor.replace('0x', '')}:{device.replace('0x', '')}",
                    "provenance": "driver-reported",
                })
    return {
        "platform": "linux",
        "collector": "linux_pci",
        "stub": False,
        "keys": keys,
        "fixture": False,
    }


def collect_windows(*, fixtures=None):
    if not fixtures:
        return {
            "platform": "windows",
            "collector": "windows_pci",
            "stub": False,
            "keys": [],
            "wall": "Windows live PCI enumeration is the owner step",
            "fixture": False,
        }
    data = _load_fixture(fixtures)
    return {
        "platform": "windows",
        "collector": "windows_pci",
        "stub": False,
        "keys": data.get("keys") or [],
        "fixture": True,
        "label": data.get("label"),
    }


def _stub(platform, fixtures):
    if not fixtures:
        return {
            "platform": platform,
            "collector": f"{platform}_stub",
            "stub": True,
            "keys": [],
            "wall": f"{platform} collector parses fixture output only",
            "fixture": False,
        }
    data = _load_fixture(fixtures)
    return {
        "platform": platform,
        "collector": f"{platform}_stub",
        "stub": True,
        "keys": data.get("keys") or [],
        "fixture": True,
        "label": data.get("label"),
    }


def collect_apple(*, fixtures=None):
    if fixtures:
        data = _load_fixture(fixtures)
        return {
            "platform": "apple",
            "collector": "apple",
            "stub": False,
            "keys": data.get("keys") or [],
            "fixture": True,
            "label": data.get("label"),
        }
    if platform.system() != "Darwin":
        return {
            "platform": "apple",
            "collector": "apple",
            "stub": False,
            "keys": [],
            "wall": "Apple collector live path requires macOS",
            "fixture": False,
        }
    from adapters.metal import MetalAdapter
    facts = MetalAdapter().collect_facts()
    keys = []
    mapping = (
        ("hw_model", facts.get("hw_model")),
        ("chip_brand", facts.get("chip_brand")),
        ("ioreg_gpu_cores", facts.get("ioreg_gpu_cores")),
        ("ane_presence", facts.get("ane_presence")),
        ("metal_gpu_family", facts.get("metal_gpu_family")),
    )
    for key_type, value in mapping:
        if value in (None, ""):
            continue
        keys.append({
            "key_type": key_type,
            key_type: value,
            "provenance": "driver-reported",
        })
    rec = {
        "platform": "apple",
        "collector": "apple",
        "stub": False,
        "keys": keys,
        "fixture": False,
    }
    if facts.get("walls"):
        rec["walls"] = facts["walls"]
    if not keys:
        rec["wall"] = "Apple identity keys unread"
    return rec


def collect_android(*, fixtures=None):
    return _stub("android", fixtures)


def collect_device_tree(*, fixtures=None):
    return _stub("device-tree", fixtures)


def collect_riscv(*, fixtures=None):
    return _stub("riscv", fixtures)


COLLECTORS = {
    "linux": collect_linux,
    "windows": collect_windows,
    "apple": collect_apple,
    "android": collect_android,
    "device-tree": collect_device_tree,
    "device_tree": collect_device_tree,
    "riscv": collect_riscv,
}


def collect(platform, *, fixtures=None):
    fn = COLLECTORS.get(platform)
    if not fn:
        raise ValueError(f"unknown collector platform {platform!r}")
    return fn(fixtures=fixtures)
