"""NPU adapter stubs: detect presence and wall unimplemented runs.

Drivers: AMD XDNA / XDNA 2 (`amdxdna`), Intel NPU (`intel_vpu`),
Apple Neural Engine. Detection records the device; probe runs are a
recorded wall. BLOCKED is not a status.
"""
from __future__ import annotations

import os
from pathlib import Path

from adapters.base import Adapter, ok_result, read_text, wall_result


def _pci_driver_devices(driver_name, pci_root="/sys/bus/pci/devices"):
    root = Path(pci_root)
    found = []
    if not root.is_dir():
        return found
    for path in sorted(root.iterdir()):
        driver = path / "driver"
        try:
            bound = Path(os.path.realpath(driver)).name if driver.exists() else None
        except OSError:
            bound = None
        if bound != driver_name:
            continue
        found.append({
            "pci": path.name,
            "vendor_id": (read_text(path / "vendor") or "").strip() or None,
            "device_id": (read_text(path / "device") or "").strip() or None,
            "driver": driver_name,
            "platform_path": str(path),
        })
    return found


def _accel_nodes(dev_root="/dev/accel"):
    root = Path(dev_root)
    if not root.is_dir():
        return []
    return sorted(str(p) for p in root.iterdir() if p.name.startswith("accel"))


class NpuStubAdapter(Adapter):
    implemented = False
    driver_name = None
    stub_reason = "NPU adapter detected presence; probe runs are not implemented"

    def enumerate_devices(self):
        devices = []
        walls = []
        pci_devs = _pci_driver_devices(self.driver_name) if self.driver_name else []
        accel = _accel_nodes()
        for i, raw in enumerate(pci_devs):
            devices.append({
                "id": f"{self.name}:{i}",
                "adapter": self.name,
                "vendor": self.vendor,
                "kind": "npu",
                "index": i,
                "arch": self.name,
                "name": f"{self.vendor} NPU ({self.driver_name})",
                "pci": raw.get("pci"),
                "vendor_id": raw.get("vendor_id"),
                "device_id": raw.get("device_id"),
                "driver": raw.get("driver"),
            })
        if not devices and accel and self.driver_name:
            # Accel nodes without a PCI bind still record presence.
            devices.append({
                "id": f"{self.name}:0",
                "adapter": self.name,
                "vendor": self.vendor,
                "kind": "npu",
                "index": 0,
                "arch": self.name,
                "name": f"{self.vendor} NPU ({self.driver_name})",
                "platform_path": accel[0],
                "driver": self.driver_name,
            })
        walls.append(self.adapter_wall(self.stub_reason, path=self.name))
        if not devices:
            walls.append(self.adapter_wall(
                f"{self.driver_name or self.name} not present on this host",
                path=self.driver_name or self.name))
        evidence = (
            ", ".join(d.get("pci") or d["id"] for d in devices)
            if devices else walls[-1]["reason"]
        )
        return ok_result(
            adapter=self.name, vendor=self.vendor,
            payload={"devices": devices, "walls": walls},
            evidence=evidence,
        )

    def _wall(self, device_id, method):
        return wall_result(
            adapter=self.name, vendor=self.vendor, device=device_id,
            reason=f"{self.stub_reason} ({method})", path=self.name,
        )

    def read_identity(self, device_id):
        listing = self.enumerate_devices()
        for dev in listing.get("devices") or []:
            if device_id in (dev.get("id"), str(dev.get("index")), dev.get("pci")):
                return ok_result(
                    adapter=self.name, vendor=self.vendor, device=dev["id"],
                    payload={"identity": {
                        "vendor": self.vendor,
                        "arch": dev.get("arch"),
                        "name": dev.get("name"),
                        "driver": dev.get("driver"),
                        "pci": dev.get("pci"),
                    }},
                    evidence="NPU identity from driver bind; runs unimplemented",
                )
        return self._wall(device_id, "read_identity")

    def read_sensors(self, device_id):
        return self._wall(device_id, "read_sensors")

    def compile_and_run_probe(self, device_id, probe=None):
        return self._wall(device_id, "compile_and_run_probe")

    def list_isa(self, device_id):
        return self._wall(device_id, "list_isa")


class AmdXdnaAdapter(NpuStubAdapter):
    name = "amdxdna"
    vendor = "amd"
    driver_name = "amdxdna"
    stub_reason = (
        "AMD XDNA/XDNA 2 NPU adapter detects presence; probe runs are "
        "not implemented (recorded wall)"
    )


class IntelVpuAdapter(NpuStubAdapter):
    name = "intel_vpu"
    vendor = "intel"
    driver_name = "intel_vpu"
    stub_reason = (
        "Intel NPU (intel_vpu) adapter detects presence; probe runs are "
        "not implemented (recorded wall)"
    )


class AppleAneAdapter(NpuStubAdapter):
    name = "apple_ane"
    vendor = "apple"
    driver_name = None
    stub_reason = (
        "Apple Neural Engine adapter detects presence; probe runs are "
        "not implemented (recorded wall)"
    )

    def enumerate_devices(self):
        devices = []
        walls = [self.adapter_wall(self.stub_reason, path=self.name)]
        # Darwin-only presence; Linux CI records the wall.
        ane = Path("/dev/ane")
        iokit = Path("/System/Library/Extensions/AppleNeuralEngine.kext")
        if ane.exists() or iokit.exists():
            devices.append({
                "id": "apple_ane:0",
                "adapter": self.name,
                "vendor": self.vendor,
                "kind": "npu",
                "index": 0,
                "arch": "ane",
                "name": "Apple Neural Engine",
                "platform_path": str(ane if ane.exists() else iokit),
            })
        else:
            walls.append(self.adapter_wall(
                "Apple Neural Engine not present on this host",
                path="ane"))
        evidence = devices[0]["name"] if devices else walls[-1]["reason"]
        return ok_result(
            adapter=self.name, vendor=self.vendor,
            payload={"devices": devices, "walls": walls},
            evidence=evidence,
        )


class MetalAdapter(Adapter):
    """Apple/Metal GPU detection stub. Runs are a recorded wall."""

    name = "metal"
    vendor = "apple"
    implemented = False
    stub_reason = (
        "Apple/Metal adapter is not implemented; this is a recorded wall, "
        "not a missing device claim"
    )

    def enumerate_devices(self):
        devices = []
        walls = [self.adapter_wall(self.stub_reason, path=self.name)]
        metal = Path("/System/Library/Frameworks/Metal.framework")
        if metal.exists():
            devices.append({
                "id": "metal:0",
                "adapter": self.name,
                "vendor": self.vendor,
                "kind": "gpu",
                "index": 0,
                "arch": "metal",
                "name": "Apple Metal device",
                "platform_path": str(metal),
            })
        evidence = devices[0]["name"] if devices else self.stub_reason
        return ok_result(
            adapter=self.name, vendor=self.vendor,
            payload={"devices": devices, "walls": walls},
            evidence=evidence,
        )

    def _wall(self, device_id, method):
        return wall_result(
            adapter=self.name, vendor=self.vendor, device=device_id,
            reason=f"{self.stub_reason} ({method})", path=self.name,
        )

    def read_identity(self, device_id):
        return self._wall(device_id, "read_identity")

    def read_sensors(self, device_id):
        return self._wall(device_id, "read_sensors")

    def compile_and_run_probe(self, device_id, probe=None):
        return self._wall(device_id, "compile_and_run_probe")

    def list_isa(self, device_id):
        return self._wall(device_id, "list_isa")
