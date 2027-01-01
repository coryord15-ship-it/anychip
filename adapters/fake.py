"""Fixture-driven adapter so CI can exercise the interface with no GPU.

Fixture values are labeled as fixture data. They are not live
measurements and must not be copied into campaign records.
"""
from __future__ import annotations

import json
import os

from adapters.base import Adapter, ok_result, wall_result


class FakeAdapter(Adapter):
    implemented = True

    def __init__(self, name, spec):
        self.name = name
        self.vendor = spec.get("vendor")
        self.spec = spec or {}
        self.implemented = spec.get("implemented", True)
        self._devices = list(spec.get("devices") or [])
        self._walls = list(spec.get("walls") or [])

    def _device(self, device_id):
        for dev in self._devices:
            if device_id in (dev.get("id"), dev.get("arch"),
                             str(dev.get("index")), dev.get("name")):
                return dev
        return None

    def enumerate_devices(self):
        walls = []
        for reason in self._walls:
            walls.append(self.adapter_wall(reason, path="fixture"))
        if not self.implemented and not walls:
            walls.append(self.adapter_wall(
                self.spec.get("stub_reason")
                or f"{self.name} adapter is not implemented",
                path="fixture"))
        devices = []
        for raw in self._devices:
            devices.append({
                "id": raw["id"],
                "adapter": self.name,
                "vendor": raw.get("vendor", self.vendor),
                "kind": raw.get("kind"),
                "index": raw.get("index"),
                "arch": raw.get("arch"),
                "name": raw.get("name"),
                "sku": raw.get("sku") or raw.get("name"),
            })
        evidence = (
            ", ".join(d.get("name") or d["id"] for d in devices)
            if devices else (walls[0]["reason"] if walls else "no devices")
        )
        return ok_result(
            adapter=self.name, vendor=self.vendor,
            payload={"devices": devices, "walls": walls, "fixture": True},
            evidence=evidence,
            extra_boundary={"fixture": True,
                            "note": "fixture listing; not a live measurement"},
        )

    def read_identity(self, device_id):
        dev = self._device(device_id)
        if dev is None:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="device not in fixture", path="fixture",
                extra_boundary={"fixture": True},
            )
        ident = dict(dev.get("identity") or {})
        ident.setdefault("vendor", dev.get("vendor", self.vendor))
        ident.setdefault("arch", dev.get("arch"))
        ident.setdefault("sku", dev.get("sku") or dev.get("name"))
        ident.setdefault("name", dev.get("name"))
        ident.setdefault("firmware", None)
        ident.setdefault("driver", None)
        return ok_result(
            adapter=self.name, vendor=ident.get("vendor"), device=dev["id"],
            payload={"identity": ident, "fixture": True},
            evidence="identity from fixture; not a live measurement",
            extra_boundary={"fixture": True},
        )

    def read_sensors(self, device_id):
        dev = self._device(device_id)
        if dev is None:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="device not in fixture", path="fixture",
                extra_boundary={"fixture": True},
            )
        sensors = dev.get("sensors")
        if not sensors:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason="fixture records no sensor values",
                path="fixture", extra_boundary={"fixture": True},
            )
        return ok_result(
            adapter=self.name, vendor=dev.get("vendor", self.vendor),
            device=dev["id"],
            payload={"sensors": sensors, "fixture": True},
            evidence="sensors from fixture; not a live measurement",
            extra_boundary={"fixture": True},
        )

    def compile_and_run_probe(self, device_id, probe=None):
        dev = self._device(device_id)
        if dev is None:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="device not in fixture", path="fixture",
                extra_boundary={"fixture": True},
            )
        probe_rec = dev.get("probe") or {
            "status": "wall",
            "reason": "fixture does not compile or run a probe",
        }
        if probe_rec.get("status") == "wall" or not probe_rec.get("ran"):
            return wall_result(
                adapter=self.name, vendor=dev.get("vendor", self.vendor),
                device=dev["id"],
                reason=probe_rec.get("reason")
                or "fixture does not compile or run a probe",
                path="fixture", extra_boundary={"fixture": True},
            )
        return ok_result(
            adapter=self.name, vendor=dev.get("vendor", self.vendor),
            device=dev["id"],
            payload={"probe": probe_rec, "fixture": True},
            evidence="probe result from fixture; not a live run",
            extra_boundary={"fixture": True},
        )

    def list_isa(self, device_id):
        dev = self._device(device_id)
        if dev is None:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="device not in fixture", path="fixture",
                extra_boundary={"fixture": True},
            )
        isa = list(dev.get("isa") or [])
        if not isa:
            return wall_result(
                adapter=self.name, vendor=dev.get("vendor", self.vendor),
                device=dev["id"],
                reason="fixture records no ISA list",
                path="fixture", extra_boundary={"fixture": True},
            )
        return ok_result(
            adapter=self.name, vendor=dev.get("vendor", self.vendor),
            device=dev["id"],
            payload={"isa": isa, "arch": dev.get("arch"), "fixture": True},
            evidence="ISA list from fixture; not a live disassembly",
            extra_boundary={"fixture": True},
        )


def load_fixture(path):
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict) or "adapters" not in data:
        raise ValueError(f"{path}: fixture must be an object with adapters")
    return data


def adapters_from_fixture(path):
    data = load_fixture(path)
    out = []
    for name, spec in data["adapters"].items():
        out.append(FakeAdapter(name, spec or {}))
    return out


def default_fixture_path():
    here = os.path.dirname(os.path.abspath(__file__))
    repo = os.path.dirname(here)
    return os.path.join(repo, "tests", "fixtures", "adapters",
                        "owner-roster.json")
