"""CUDA adapter. Phase 11 makes the Phase 1 stub real.

Enumerates NVIDIA devices through nvidia-smi (and optional CUDA device
attributes). DGX Spark / GB10 is classified from unified-memory
hardware facts, never from a marketing name alone.

A missing nvidia-smi or CUDA runtime is a recorded wall. BLOCKED is
not a status. Fixture listings are labelled and are not measurements.
"""
from __future__ import annotations

import csv
import io
import json
import os
from pathlib import Path

from adapters.base import (
    Adapter,
    ok_result,
    run_cmd,
    wall_result,
    which,
)

FIXTURE_LABEL = "FIXTURE DATA - not a real measurement"

QUERY_FIELDS = (
    "index",
    "name",
    "uuid",
    "pci.bus_id",
    "memory.total",
    "compute_cap",
    "driver_version",
)


def _load_fixture(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not data.get("fixture"):
        raise ValueError(f"{path}: CUDA fixture must set fixture=true")
    label = data.get("label") or ""
    if "FIXTURE DATA" not in label:
        raise ValueError(f"{path}: CUDA fixture must be labelled FIXTURE DATA")
    return data


def parse_nvidia_smi_csv(text):
    """Parse nvidia-smi --query-gpu CSV (noheader or with header)."""
    rows = []
    raw = (text or "").strip()
    if not raw:
        return rows
    sample = raw.splitlines()[0].lower()
    has_header = "index" in sample and "name" in sample
    reader = csv.reader(io.StringIO(raw))
    header = None
    for i, cols in enumerate(reader):
        cols = [c.strip() for c in cols]
        if not cols or all(c == "" for c in cols):
            continue
        if i == 0 and has_header:
            header = [c.lower().replace(" ", "_") for c in cols]
            continue
        if header:
            rec = {header[j]: cols[j] if j < len(cols) else None
                   for j in range(len(header))}
        else:
            rec = {
                "index": cols[0] if len(cols) > 0 else None,
                "name": cols[1] if len(cols) > 1 else None,
                "uuid": cols[2] if len(cols) > 2 else None,
                "pci.bus_id": cols[3] if len(cols) > 3 else None,
                "memory.total": cols[4] if len(cols) > 4 else None,
                "compute_cap": cols[5] if len(cols) > 5 else None,
                "driver_version": cols[6] if len(cols) > 6 else None,
            }
        rows.append(rec)
    return rows


def _pci_from_bus_id(bus_id):
    text = (bus_id or "").strip()
    if not text:
        return None
    # nvidia-smi prints 00000000:01:00.0; inventory wants 0000:01:00.0
    parts = text.split(":")
    if len(parts) == 3 and len(parts[0]) > 4:
        return f"{parts[0][-4:]}:{parts[1]}:{parts[2]}".lower()
    return text.lower()


def _memory_bytes(value):
    text = str(value or "").strip().lower().replace(",", "")
    if not text or text in ("n/a", "[n/a]", "none"):
        return None
    mult = 1
    if text.endswith("mib") or text.endswith("mb"):
        mult = 1024 * 1024
        text = text.replace("mib", "").replace("mb", "").strip()
    elif text.endswith("gib") or text.endswith("gb"):
        mult = 1024 * 1024 * 1024
        text = text.replace("gib", "").replace("gb", "").strip()
    try:
        return int(float(text) * mult)
    except ValueError:
        return None


def cuda_device_attributes():
    """Best-effort CUDA driver attributes. Missing library is a wall."""
    try:
        import ctypes
        lib = None
        for name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
        if lib is None:
            return None, "libcuda not found"
        if lib.cuInit(0) != 0:
            return None, "cuInit failed"
        count = ctypes.c_int()
        if lib.cuDeviceGetCount(ctypes.byref(count)) != 0:
            return None, "cuDeviceGetCount failed"
        # CU_DEVICE_ATTRIBUTE_INTEGRATED = 18
        # CU_DEVICE_ATTRIBUTE_UNIFIED_ADDRESSING = 41
        out = []
        for i in range(count.value):
            dev = ctypes.c_int()
            if lib.cuDeviceGet(ctypes.byref(dev), i) != 0:
                continue
            integrated = ctypes.c_int()
            unified = ctypes.c_int()
            lib.cuDeviceGetAttribute(ctypes.byref(integrated), 18, dev)
            lib.cuDeviceGetAttribute(ctypes.byref(unified), 41, dev)
            out.append({
                "index": i,
                "integrated": bool(integrated.value),
                "unified_addressing": bool(unified.value),
            })
        return out, None
    except Exception as exc:  # pragma: no cover - host without CUDA
        return None, str(exc)


class CudaAdapter(Adapter):
    name = "cuda"
    vendor = "nvidia"
    implemented = True

    def __init__(self, fixtures=None):
        self.fixtures = fixtures or os.environ.get("ANYCHIP_CUDA_FIXTURES")

    def _fixture(self):
        if not self.fixtures:
            return None
        return _load_fixture(self.fixtures)

    def enumerate_devices(self):
        fixture = self._fixture()
        walls = []
        devices = []
        extra = {}
        rows = []
        attrs = None
        driver = None
        if fixture:
            extra = {
                "fixture": True,
                "note": "fixture listing; not a live measurement",
            }
            rows = parse_nvidia_smi_csv(fixture.get("nvidia_smi") or "")
            attrs = list(fixture.get("cuda_attributes") or [])
            driver = fixture.get("driver_version")
        else:
            smi = which("nvidia-smi")
            if not smi:
                wall = self.adapter_wall(
                    "nvidia-smi not found; CUDA adapter records the wall",
                    path="nvidia-smi")
                return ok_result(
                    adapter=self.name, vendor=self.vendor,
                    payload={"devices": [], "walls": [wall]},
                    evidence=wall["reason"],
                )
            query = ",".join(QUERY_FIELDS)
            rc, out, err = run_cmd(
                [smi, f"--query-gpu={query}", "--format=csv,noheader"],
                timeout=30)
            if rc != 0:
                walls.append(self.adapter_wall(
                    f"nvidia-smi rc={rc}: {(err or out).strip()[:200]}",
                    path=smi))
            else:
                rows = parse_nvidia_smi_csv(out)
            attrs, attr_wall = cuda_device_attributes()
            if attr_wall:
                walls.append(self.adapter_wall(attr_wall, path="libcuda"))

        attr_by_index = {}
        for item in attrs or []:
            try:
                attr_by_index[int(item.get("index"))] = item
            except (TypeError, ValueError):
                continue

        unified_hint = bool((fixture or {}).get("unified_memory"))
        for i, row in enumerate(rows):
            try:
                index = int(row.get("index") if row.get("index") is not None else i)
            except (TypeError, ValueError):
                index = i
            attr = attr_by_index.get(index) or {}
            integrated = bool(attr.get("integrated"))
            unified_addr = bool(attr.get("unified_addressing"))
            # Unified SoC memory is a hardware attribute, not a name.
            unified = unified_hint or integrated
            cc = (row.get("compute_cap") or row.get("compute_capability")
                  or "").strip() or None
            pci = _pci_from_bus_id(row.get("pci.bus_id") or row.get("pci_bus_id"))
            mem = _memory_bytes(row.get("memory.total") or row.get("memory_total"))
            driver = driver or row.get("driver_version")
            devices.append({
                "id": f"cuda:{index}",
                "adapter": self.name,
                "vendor": self.vendor,
                "kind": "soc-unified" if unified else "gpu",
                "index": index,
                "arch": f"sm_{cc.replace('.', '')}" if cc else None,
                "name": row.get("name"),
                "sku": row.get("name"),
                "uuid": row.get("uuid"),
                "pci": pci,
                "compute_capability": cc,
                "memory_bytes": mem,
                "memory_kind": "unified" if unified else None,
                "unified_memory": unified or None,
                "soc_unified": unified or None,
                "integrated": integrated or None,
                "unified_addressing": unified_addr or None,
                "driver": driver,
                "cuda_index": index,
            })
        if not devices and not walls:
            walls.append(self.adapter_wall(
                "nvidia-smi listed no CUDA devices", path="nvidia-smi"))
        evidence = (
            ", ".join(d.get("name") or d["id"] for d in devices)
            if devices else (walls[0]["reason"] if walls else "no CUDA devices")
        )
        return ok_result(
            adapter=self.name, vendor=self.vendor,
            payload={"devices": devices, "walls": walls,
                     "fixture": bool(fixture)},
            evidence=evidence, extra_boundary=extra or None,
        )

    def _resolve(self, device_id):
        listing = self.enumerate_devices()
        for dev in listing.get("devices") or []:
            if device_id in (dev.get("id"), str(dev.get("index")),
                             dev.get("arch"), dev.get("name"),
                             dev.get("uuid")):
                return dev, listing
        return None, listing

    def read_identity(self, device_id):
        dev, listing = self._resolve(device_id)
        if dev is None:
            reason = "CUDA device not found"
            if listing.get("walls"):
                reason = listing["walls"][0].get("reason") or reason
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason=reason, path=self.name,
            )
        ident = {
            "vendor": self.vendor,
            "arch": dev.get("arch"),
            "sku": dev.get("sku") or dev.get("name"),
            "name": dev.get("name"),
            "compute_capability": dev.get("compute_capability"),
            "pci": dev.get("pci"),
            "uuid": dev.get("uuid"),
            "driver": dev.get("driver"),
            "firmware": None,
            "memory_kind": dev.get("memory_kind"),
            "unified_memory": dev.get("unified_memory"),
        }
        return ok_result(
            adapter=self.name, vendor=self.vendor, device=dev["id"],
            payload={"identity": ident, "fixture": listing.get("fixture")},
            evidence="CUDA identity from nvidia-smi"
            + (" fixture" if listing.get("fixture") else ""),
            extra_boundary={"fixture": bool(listing.get("fixture"))} if listing.get("fixture") else None,
        )

    def read_sensors(self, device_id):
        fixture = self._fixture()
        dev, listing = self._resolve(device_id)
        if dev is None:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="CUDA device not found", path=self.name,
            )
        if fixture:
            sensors = (fixture.get("sensors") or {})
            if not sensors:
                return wall_result(
                    adapter=self.name, vendor=self.vendor, device=dev["id"],
                    reason="CUDA fixture records no sensor values",
                    path="fixture", extra_boundary={"fixture": True},
                )
            return ok_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                payload={"sensors": sensors, "fixture": True,
                         "label": FIXTURE_LABEL,
                         "verification": "UNVERIFIED"},
                evidence="sensors from fixture; not a live measurement",
                extra_boundary={"fixture": True},
            )
        smi = which("nvidia-smi")
        if not smi:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason="nvidia-smi not found", path="nvidia-smi",
            )
        rc, out, err = run_cmd([
            smi,
            "--query-gpu=temperature.gpu,power.draw,clocks.sm,utilization.gpu",
            "--format=csv,noheader,nounits",
            "-i", str(dev.get("index") or 0),
        ], timeout=20)
        if rc != 0:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason=f"nvidia-smi sensors rc={rc}: {(err or out)[:200]}",
                path=smi,
            )
        parts = [p.strip() for p in (out or "").split(",")]
        sensors = {
            "temperature_c": parts[0] if parts else None,
            "power_w": parts[1] if len(parts) > 1 else None,
            "clock_sm_mhz": parts[2] if len(parts) > 2 else None,
            "utilization_pct": parts[3] if len(parts) > 3 else None,
        }
        return ok_result(
            adapter=self.name, vendor=self.vendor, device=dev["id"],
            payload={"sensors": sensors, "verification": "UNVERIFIED"},
            evidence="nvidia-smi sensor query",
        )

    def compile_and_run_probe(self, device_id, probe=None):
        fixture = self._fixture()
        dev, listing = self._resolve(device_id)
        if fixture:
            return wall_result(
                adapter=self.name, vendor=self.vendor,
                device=(dev or {}).get("id") or device_id,
                reason=(
                    "fixture path does not compile or run a CUDA probe; "
                    "live run is the owner step"
                ),
                path="fixture", extra_boundary={"fixture": True},
            )
        if dev is None:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="CUDA device not found", path=self.name,
            )
        nvcc = which("nvcc")
        if not nvcc:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason="nvcc not found; CUDA probe is a recorded wall",
                path="nvcc",
            )
        return wall_result(
            adapter=self.name, vendor=self.vendor, device=dev["id"],
            reason=(
                "live CUDA probe execution is the owner step; "
                "this tree records no invented timings"
            ),
            path=nvcc,
        )

    def list_isa(self, device_id):
        dev, listing = self._resolve(device_id)
        if dev is None:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=device_id,
                reason="CUDA device not found", path=self.name,
            )
        cc = dev.get("compute_capability")
        if not cc:
            return wall_result(
                adapter=self.name, vendor=self.vendor, device=dev["id"],
                reason="CUDA compute capability unread", path=self.name,
            )
        isa = [f"sm_{cc.replace('.', '')}", f"compute_{cc.replace('.', '')}"]
        return ok_result(
            adapter=self.name, vendor=self.vendor, device=dev["id"],
            payload={"isa": isa, "arch": isa[0],
                     "compute_capability": cc,
                     "fixture": bool(listing.get("fixture"))},
            evidence="CUDA ISA from compute capability"
            + (" fixture" if listing.get("fixture") else ""),
        )
