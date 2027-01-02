"""Collect, merge, and stamp a system inventory.

Sightings from ROCm, Vulkan, sysfs, KFD, and NPU adapters that name the
same PCI address (or platform path) become one device record. Phase 10
attribution cross-checks are imported from trust.attribution.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from adapters.base import read_text, utc_now
from inventory.classify import classify_device, classify_status
from inventory.ids import merge_key, stable_id_for
from inventory.silicon import (
    gfx_from_kfd_target,
    is_apu_silicon,
    is_unified_apu_silicon,
    pending_status,
    silicon_family,
)
from inventory.stamp import stamp_record
from inventory.topology import attach_topology, parse_kfd_topology
from trust.attribution import (
    build_inventory as attribution_inventory,
    check_attribution,
    drm_card_name,
    hwmon_name,
    inventory_from_fixture as attribution_from_fixture,
    normalize_pci,
)

FIXTURE_LABEL = "FIXTURE DATA - not a real measurement"
PCI_CLASS_DISPLAY = "0x03"
PCI_CLASS_ACCEL = "0x12"


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent


def load_inventory_fixture(path):
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"{path}: inventory fixture must be an object")
    if not data.get("fixture"):
        raise ValueError(f"{path}: inventory fixture must set fixture=true")
    label = data.get("label") or ""
    if "FIXTURE DATA" not in label:
        raise ValueError(f"{path}: inventory fixture must be labelled FIXTURE DATA")
    data["_path"] = str(path)
    return data


def _first(*values):
    for value in values:
        if value not in (None, "", [], {}):
            return value
    return None


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, list):
        return list(value)
    return [value]


def _merge_unique(dst, values):
    for value in _as_list(values):
        if value in (None, ""):
            continue
        if value not in dst:
            dst.append(value)
    return dst


def _sighting_signals(raw):
    signals = dict(raw.get("class_signals") or {})
    for key in (
        "kind", "driver", "driver_name", "npu_driver", "vulkan_device_type",
        "memory_kind", "memory_type", "unified_memory", "kfd_apu", "apu",
        "pci_integrated", "integrated", "pci_discrete", "kfd_local_mem_size",
        "uses_system_memory", "soc_unified", "npu", "cpu_package",
        "arch", "vendor_id", "device_id",
        "passthrough", "disabled", "enabled", "hardware_present",
        "driver_missing", "unsupported", "unsupported_reason",
    ):
        if key in raw and key not in signals:
            signals[key] = raw[key]
    if raw.get("kind") and "kind" not in signals:
        signals["kind"] = raw.get("kind")
    status_signals = raw.get("status_signals") or {}
    for key, value in status_signals.items():
        signals.setdefault(key, value)
    return signals


def sighting_from_raw(raw, *, source=None):
    raw = dict(raw or {})
    source = source or raw.get("source") or raw.get("adapter")
    pci = normalize_pci(raw.get("pci") or raw.get("bdf"))
    rec = {
        "source": source,
        "adapter": raw.get("adapter") or source,
        "kind": raw.get("kind"),
        "name": raw.get("name"),
        "vendor": raw.get("vendor"),
        "arch": raw.get("arch"),
        "isa": list(raw.get("isa") or ([raw["arch"]] if raw.get("arch") else [])),
        "pci": pci,
        "vendor_id": raw.get("vendor_id"),
        "device_id": raw.get("device_id") or raw.get("pci_device_id"),
        "platform_path": raw.get("platform_path") or raw.get("path"),
        "cpu_package": raw.get("cpu_package"),
        "ccd": raw.get("ccd"),
        "ccds": list(raw.get("ccds") or []),
        "drm_card": drm_card_name(raw.get("drm_card")),
        "drm_render": raw.get("drm_render"),
        "hwmon": hwmon_name(raw.get("hwmon")) if raw.get("hwmon") else None,
        "hip_index": raw.get("hip_index"),
        "cuda_index": raw.get("cuda_index"),
        "level_zero_index": raw.get("level_zero_index"),
        "vulkan_index": raw.get("vulkan_index"),
        "memory": raw.get("memory") or {
            "kind": (raw.get("class_signals") or {}).get("memory_kind")
            or raw.get("memory_kind"),
            "bytes": raw.get("memory_bytes"),
        },
        "driver": raw.get("driver") or (raw.get("status_signals") or {}).get("driver"),
        "driver_version": raw.get("driver_version")
        or (raw.get("status_signals") or {}).get("driver_version"),
        "adapter_id": raw.get("adapter_id") or raw.get("id"),
        "class_signals": raw.get("class_signals") or {},
        "status_signals": raw.get("status_signals") or {},
        "note": raw.get("note"),
        "shader_engines": raw.get("shader_engines"),
        "shader_arrays_per_engine": raw.get("shader_arrays_per_engine"),
        "compute_units_per_shader_array": raw.get(
            "compute_units_per_shader_array") or raw.get("cu_per_simd_array"),
        "enabled_cus": raw.get("enabled_cus"),
        "topology_source": raw.get("topology_source"),
        "cu_per_simd_array": raw.get("cu_per_simd_array"),
    }
    rec["class_signals"] = _sighting_signals({**raw, **rec})
    return rec


def _empty_device(key):
    return {
        "merge_key": key,
        "stable_id": None,
        "class": None,
        "vendor": None,
        "name": None,
        "arch": None,
        "isa": [],
        "pci": None,
        "vendor_id": None,
        "device_id": None,
        "platform_path": None,
        "cpu_package": None,
        "ccds": [],
        "drm_card": None,
        "drm_render": None,
        "hwmon": None,
        "hip_index": None,
        "cuda_index": None,
        "level_zero_index": None,
        "vulkan_index": None,
        "memory": {"kind": None, "bytes": None},
        "driver": None,
        "driver_version": None,
        "adapters": [],
        "sources": [],
        "status": None,
        "status_reason": None,
        "aliases": [],
        "classification_evidence": [],
        "attribution": None,
        "walls": [],
        "sightings": 0,
        "family": None,
        "pending_status": None,
        "topology": None,
        "shader_engines": None,
        "shader_arrays_per_engine": None,
        "compute_units_per_shader_array": None,
        "enabled_cus": None,
        "topology_source": None,
    }


def _placeholder_name(value):
    if value in (None, ""):
        return True
    text = str(value).strip().lower()
    return text in ("none", "unknown", "ip discovery", "ip_discovery")


def merge_sightings(sightings):
    """Merge adapter/sysfs sightings of the same chip into one record."""
    groups = {}
    order = []
    for raw in sightings or []:
        sighting = raw if "class_signals" in raw and "source" in raw else (
            sighting_from_raw(raw))
        key = merge_key(sighting)
        if not key:
            continue
        if key not in groups:
            groups[key] = _empty_device(key)
            order.append(key)
        dev = groups[key]
        dev["sightings"] += 1
        _merge_unique(dev["sources"], sighting.get("source"))
        _merge_unique(dev["adapters"], sighting.get("adapter"))
        for field in (
            "vendor", "name", "arch", "pci", "vendor_id", "device_id",
            "platform_path", "cpu_package", "drm_card", "drm_render",
            "hwmon", "driver", "driver_version",
        ):
            incoming = sighting.get(field)
            if field == "name" and _placeholder_name(incoming):
                incoming = None
            current = dev.get(field)
            if field == "name" and _placeholder_name(current):
                current = None
                dev[field] = None
            # Adapter marketing names replace a missing or placeholder name.
            if field == "name" and incoming and sighting.get("adapter") not in (
                    None, "sysfs"):
                if not current or sighting.get("adapter") in ("rocm", "vulkan"):
                    dev[field] = incoming
                    continue
            if current in (None, "") and incoming not in (None, ""):
                dev[field] = incoming
        for field in (
            "hip_index", "cuda_index", "level_zero_index", "vulkan_index",
        ):
            if dev.get(field) is None and sighting.get(field) is not None:
                dev[field] = sighting.get(field)
        attach_topology(dev, sighting)
        _merge_unique(dev["isa"], sighting.get("isa"))
        _merge_unique(dev["ccds"], sighting.get("ccds") or (
            [sighting["ccd"]] if sighting.get("ccd") is not None else []))
        mem = sighting.get("memory") or {}
        incoming_kind = mem.get("kind")
        current_kind = (dev.get("memory") or {}).get("kind")
        incoming_signals = sighting.get("class_signals") or {}
        apu_override = (
            incoming_kind in ("shared", "unified", "gtt", "system")
            and (
                incoming_signals.get("kfd_apu")
                or incoming_signals.get("apu")
                or incoming_signals.get("unified_memory")
                or incoming_signals.get("soc_unified")
                or incoming_kind == "unified"
            )
        )
        if (not current_kind and incoming_kind) or (
                apu_override and current_kind == "dedicated"):
            kind_out = "shared" if incoming_kind in ("gtt", "system") else incoming_kind
            dev["memory"] = {
                "kind": kind_out,
                "bytes": mem.get("bytes") or (dev.get("memory") or {}).get("bytes"),
            }
        signals = dict(dev.get("_signals") or {})
        incoming = sighting.get("class_signals") or {}
        for key_s, value in incoming.items():
            if signals.get(key_s) in (None, "", False) and value not in (None, ""):
                signals[key_s] = value
            elif key_s not in signals:
                signals[key_s] = value
        if apu_override and signals.get("memory_kind") == "dedicated":
            signals["memory_kind"] = (
                "unified" if incoming_kind == "unified" else "shared")
        # Prefer explicit disabled/passthrough/driver-missing from any sighting.
        status_in = sighting.get("status_signals") or {}
        for flag in ("passthrough", "disabled", "driver_missing", "unsupported"):
            if status_in.get(flag) or incoming.get(flag):
                signals[flag] = True
        if status_in.get("enabled") is False or incoming.get("enabled") is False:
            signals["enabled"] = False
            signals["disabled"] = True
        if sighting.get("driver") and not signals.get("driver"):
            signals["driver"] = sighting.get("driver")
        if sighting.get("kind") and not signals.get("kind"):
            signals["kind"] = sighting.get("kind")
        dev["_signals"] = signals
    devices = []
    for key in order:
        dev = groups[key]
        signals = dev.pop("_signals", {})
        if dev.get("arch") and not signals.get("arch"):
            signals["arch"] = dev.get("arch")
        if dev.get("vendor_id") and not signals.get("vendor_id"):
            signals["vendor_id"] = dev.get("vendor_id")
        if dev.get("device_id") and not signals.get("device_id"):
            signals["device_id"] = dev.get("device_id")
        if is_apu_silicon(dev) or is_apu_silicon(signals):
            signals["apu"] = True
            signals["kfd_apu"] = True
            if (dev.get("memory") or {}).get("kind") == "dedicated":
                shared_kind = (
                    "unified" if is_unified_apu_silicon(dev)
                    or is_unified_apu_silicon(signals) else "shared")
                dev["memory"] = {
                    "kind": shared_kind,
                    "bytes": (dev.get("memory") or {}).get("bytes"),
                }
                signals["memory_kind"] = shared_kind
        if is_unified_apu_silicon(dev) or is_unified_apu_silicon(signals):
            signals["unified_memory"] = True
            signals["soc_unified"] = True
            signals["memory_kind"] = "unified"
            dev["memory"] = {
                "kind": "unified",
                "bytes": (dev.get("memory") or {}).get("bytes"),
            }
        klass, evidence = classify_device(signals)
        status, reason = classify_status(signals)
        if klass == "npu" and status == "available":
            # Presence is recorded; unimplemented runs are a wall, not BLOCKED.
            if not any(a in ("amdxdna", "intel_vpu", "apple_ane")
                       for a in dev.get("adapters") or []):
                pass
            if signals.get("runs_unimplemented") or signals.get("unsupported"):
                status, reason = "unsupported", (
                    signals.get("unsupported_reason")
                    or "NPU detected; probe runs are not implemented")
        dev["class"] = klass
        dev["classification_evidence"] = evidence
        dev["status"] = status
        dev["status_reason"] = reason
        if status != "available":
            dev["walls"].append({
                "status": "wall",
                "reason": reason or status,
                "device_status": status,
            })
        sid = stable_id_for({
            "kind": "cpu" if klass == "cpu" else klass,
            "pci": dev.get("pci"),
            "vendor_id": dev.get("vendor_id"),
            "device_id": dev.get("device_id"),
            "platform_path": dev.get("platform_path"),
            "cpu_package": dev.get("cpu_package") if klass == "cpu" else None,
        }) or key
        dev["stable_id"] = sid
        if not dev.get("name") or _placeholder_name(dev.get("name")):
            # Never invent a marketing name from an unknown PCI ID.
            dev["name"] = None
            dev["name_unknown_reason"] = (
                "no adapter or sysfs product name was reported")
        dev["family"] = silicon_family(dev)
        pending = pending_status(dev)
        if pending:
            dev["pending_status"] = pending
        if dev.get("family") == "unknown family" and not dev.get("arch"):
            dev["arch"] = dev.get("arch")
        devices.append(dev)
    _assign_aliases(devices)
    return devices


def _assign_aliases(devices):
    gpu_i = 0
    npu_i = 0
    cpu_i = 0
    igpu_seen = False
    for dev in devices:
        aliases = []
        klass = dev.get("class")
        if klass == "cpu":
            aliases.extend(["cpu", f"cpu{cpu_i}"])
            cpu_i += 1
        elif klass == "igpu":
            aliases.append("igpu")
            igpu_seen = True
        elif klass in ("dgpu", "soc-unified"):
            aliases.append(f"gpu{gpu_i}")
            gpu_i += 1
        elif klass == "npu":
            aliases.extend([f"npu{npu_i}", "npu" if npu_i == 0 else None])
            npu_i += 1
        if dev.get("arch"):
            aliases.append(dev["arch"])
        if dev.get("pci"):
            aliases.append(dev["pci"])
        aliases.append(dev["stable_id"])
        # Unique convenience aliases only.
        seen = []
        for alias in aliases:
            if alias and alias not in seen:
                seen.append(alias)
        dev["aliases"] = seen
    _ = igpu_seen
    return devices


def apply_attribution(devices, inventory):
    """Reuse Phase 10 hwmon/PCI/HIP/DRM cross-check. Do not duplicate it."""
    if not inventory:
        return devices
    for dev in devices:
        if dev.get("class") == "cpu":
            continue
        claim = {
            "drm_card": dev.get("drm_card"),
            "pci": dev.get("pci"),
            "hwmon": dev.get("hwmon"),
            "hip_index": dev.get("hip_index"),
        }
        present = [k for k, v in claim.items() if v not in (None, "")]
        if len(present) < 2:
            continue
        verdict = check_attribution(claim, inventory)
        dev["attribution"] = {
            "ok": verdict.get("ok"),
            "status": verdict.get("status"),
            "reason": verdict.get("reason"),
            "detail": verdict.get("detail"),
        }
        if not verdict.get("ok"):
            dev["walls"].append({
                "status": "wall",
                "reason": verdict.get("reason") or "attribution mismatch",
                "detail": verdict.get("detail"),
            })
        else:
            matched = verdict.get("device") or {}
            if matched.get("drm_card") and not dev.get("drm_card"):
                dev["drm_card"] = matched.get("drm_card")
            if matched.get("hwmon") and not dev.get("hwmon"):
                dev["hwmon"] = matched.get("hwmon")
            if matched.get("hip_index") is not None and dev.get("hip_index") is None:
                dev["hip_index"] = matched.get("hip_index")
            if matched.get("pci") and not dev.get("pci"):
                dev["pci"] = matched.get("pci")
    return devices


def _stamp_devices(devices, *, fixture=False, sclk_stamp=None):
    out = []
    for dev in devices:
        rec = stamp_record(dev, sclk_stamp=sclk_stamp)
        rec["fixture"] = bool(fixture)
        if fixture:
            rec["label"] = FIXTURE_LABEL
        if "BLOCKED" in json.dumps(rec):
            rec["walls"].append({
                "status": "wall",
                "reason": "BLOCKED is not a status",
            })
        out.append(rec)
    return out


def inventory_from_fixture_payload(payload):
    sightings = [
        sighting_from_raw(raw) for raw in (payload.get("sightings") or [])
    ]
    devices = merge_sightings(sightings)
    attr_payload = payload.get("attribution_inventory")
    inventory = None
    if attr_payload:
        inventory = attribution_from_fixture(attr_payload)
        devices = apply_attribution(devices, inventory)
    devices = _stamp_devices(
        devices, fixture=True, sclk_stamp=payload.get("sclk_stamp"))
    report = {
        "schema": "anychip.inventory.v1",
        "fixture": True,
        "label": payload.get("label") or FIXTURE_LABEL,
        "generated": utc_now(),
        "host": payload.get("host") or {},
        "devices": devices,
        "n_devices": len(devices),
        "attribution_inventory": (
            inventory.get("devices") if inventory else
            (attr_payload or {}).get("devices")
        ),
        "counting_basis": devices[0]["counting_basis"] if devices else None,
        "sclk_stamp": payload.get("sclk_stamp"),
        "boundary": {
            "device": "system",
            "adapter": "inventory",
            "date": utc_now()[:10],
            "sclk_stamp": payload.get("sclk_stamp"),
        },
        "walls": [w for d in devices for w in (d.get("walls") or [])],
    }
    previous = payload.get("previous")
    if previous:
        if isinstance(previous, str):
            prev_path = Path(payload.get("_path") or ".").parent / previous
            if prev_path.is_file():
                previous = collect_inventory(fixtures=str(prev_path))
        if isinstance(previous, dict) and previous.get("devices"):
            report["diff"] = diff_inventories(previous, report)
    return report


def _read_pci_driver(path):
    driver = path / "driver"
    try:
        if driver.is_symlink() or driver.exists():
            return Path(os.path.realpath(driver)).name
    except OSError:
        return None
    return None


def _pci_enable(path):
    text = read_text(path / "enable")
    if text is None:
        return None
    text = text.strip()
    if text in ("0", "1"):
        return text == "1"
    return None


# Raphael-class iGPUs reserve a small VRAM carve-out. 4 GiB covers the
# usual firmware options without treating an 8 GiB+ discrete card as
# integrated. GTT > 2x VRAM is applied only inside that carve-out so a
# 16 GiB dGPU on a large-RAM host stays discrete.
IGPU_CARVEOUT_MAX_BYTES = 4 * 1024 ** 3


def sysfs_memory_kind(vram_bytes, gtt_bytes, *, apu=False, unified=False):
    """Classify sysfs VRAM/GTT. A missing VRAM file is not shared memory."""
    if unified:
        return "unified"
    if apu:
        return "shared"
    if vram_bytes == 0 and gtt_bytes:
        return "shared"
    small_carveout = (
        vram_bytes is not None
        and 0 < vram_bytes <= IGPU_CARVEOUT_MAX_BYTES
        and gtt_bytes
        and (
            gtt_bytes > vram_bytes
            or gtt_bytes > vram_bytes * 2
        )
    )
    if small_carveout:
        return "shared"
    if vram_bytes and vram_bytes > 0:
        return "dedicated"
    # Missing VRAM is not evidence of shared memory, even if GTT exists.
    return None


def live_pci_sightings(pci_root="/sys/bus/pci/devices"):
    root = Path(pci_root)
    sightings = []
    if not root.is_dir():
        return sightings
    for path in sorted(root.iterdir()):
        vendor = (read_text(path / "vendor") or "").strip() or None
        device = (read_text(path / "device") or "").strip() or None
        klass = (read_text(path / "class") or "").strip().lower()
        driver = _read_pci_driver(path)
        enabled = _pci_enable(path)
        is_display = klass.startswith(PCI_CLASS_DISPLAY)
        is_accel = klass.startswith(PCI_CLASS_ACCEL)
        npu = driver in ("amdxdna", "intel_vpu")
        if not (is_display or is_accel or npu):
            continue
        vendor_name = None
        vid = (vendor or "").lower()
        if vid in ("0x1002", "1002"):
            vendor_name = "amd"
        elif vid in ("0x10de", "10de"):
            vendor_name = "nvidia"
        elif vid in ("0x8086", "8086"):
            vendor_name = "intel"
        drm_card = None
        drm_render = None
        drm_dir = path / "drm"
        if drm_dir.is_dir():
            for child in sorted(drm_dir.iterdir()):
                if re.fullmatch(r"card\d+", child.name):
                    drm_card = child.name
                if child.name.startswith("renderD"):
                    drm_render = child.name
        hwmon = None
        hwmon_dir = path / "hwmon"
        if hwmon_dir.is_dir():
            nodes = sorted(
                p.name for p in hwmon_dir.iterdir() if p.name.startswith("hwmon"))
            hwmon = nodes[0] if nodes else None
        vram = read_text(path / "mem_info_vram_total")
        gtt = read_text(path / "mem_info_gtt_total")
        vram_bytes = int(vram.strip()) if vram and vram.strip().isdigit() else None
        gtt_bytes = int(gtt.strip()) if gtt and gtt.strip().isdigit() else None
        silicon = {"vendor_id": vendor, "device_id": device}
        apu = is_apu_silicon(silicon)
        unified = is_unified_apu_silicon(silicon)
        memory_kind = sysfs_memory_kind(
            vram_bytes, gtt_bytes, apu=apu, unified=unified)
        boot_vga = (read_text(path / "boot_vga") or "").strip()
        integrated = True if apu else None
        # boot_vga is recorded only. It does not decide discrete vs
        # integrated: boot_vga=1 can be a dGPU, and boot_vga=0 can be
        # an iGPU that is not the firmware console.
        # Integrated functions often sit on the CPU root complex; a missing
        # PCIe link plus shared memory is recorded as a signal, not a name.
        link = (read_text(path / "current_link_speed") or "").strip()
        if memory_kind in ("shared", "unified") and (
                not link or "unknown" in link.lower()):
            integrated = True
        product = (read_text(path / "product_name") or "").strip() or None
        if product and product.lower() in ("ip discovery", "ip_discovery"):
            product = None
        kind = "npu" if npu or is_accel else "gpu"
        sightings.append(sighting_from_raw({
            "source": "sysfs",
            "adapter": "sysfs",
            "kind": kind,
            "name": product,
            "vendor": vendor_name,
            "pci": path.name,
            "vendor_id": vendor,
            "device_id": device,
            "drm_card": drm_card,
            "drm_render": drm_render,
            "hwmon": hwmon,
            "driver": driver,
            "memory_kind": memory_kind,
            "memory_bytes": vram_bytes if memory_kind == "dedicated" else (
                gtt_bytes or vram_bytes),
            "class_signals": {
                "kind": kind,
                "memory_kind": memory_kind,
                "pci_integrated": integrated,
                "boot_vga": boot_vga or None,
                "apu": True if apu else None,
                "kfd_apu": True if apu else None,
                "unified_memory": True if unified else None,
                "soc_unified": True if unified else None,
                "vendor_id": vendor,
                "device_id": device,
                "vram_bytes": vram_bytes,
                "gtt_bytes": gtt_bytes,
                "npu_driver": driver if npu else None,
                "driver": driver,
            },
            "status_signals": {
                "driver": driver,
                "passthrough": driver in ("vfio-pci", "vfio_pci"),
                "disabled": enabled is False,
                "enabled": enabled,
                "hardware_present": True,
                "driver_missing": driver is None,
            },
            "note": f"boot_vga={boot_vga}" if boot_vga else None,
        }))
    return sightings


def live_kfd_sightings(kfd_root="/sys/class/kfd/kfd/topology/nodes"):
    root = Path(kfd_root)
    sightings = []
    if not root.is_dir():
        return sightings
    for path in sorted(root.iterdir(), key=lambda p: p.name):
        props_text = read_text(path / "properties") or ""
        props = {}
        for line in props_text.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                props[parts[0]] = parts[1]
        simd = props.get("simd_count")
        cpu_cores = props.get("cpu_cores_count")
        if cpu_cores and cpu_cores != "0" and (not simd or simd == "0"):
            continue
        if not simd or simd == "0":
            continue
        location = props.get("location_id")
        domain = props.get("domain") or "0"
        pci = None
        if location and location.isdigit():
            loc = int(location)
            bus = (loc >> 8) & 0xFF
            dev = (loc >> 3) & 0x1F
            fn = loc & 0x7
            pci = f"{int(domain):04x}:{bus:02x}:{dev:02x}.{fn:x}"
        local_mem = props.get("local_mem_size")
        kfd_name = (read_text(path / "name") or "").strip()
        arch = None
        if kfd_name.lower().startswith("gfx"):
            arch = kfd_name.split()[0].lower()
        if not arch:
            arch = gfx_from_kfd_target(props.get("gfx_target_version"))
        silicon = {
            "arch": arch,
            "vendor_id": props.get("vendor_id"),
            "device_id": props.get("device_id"),
        }
        apu = is_apu_silicon(silicon) or local_mem == "0"
        unified = is_unified_apu_silicon(silicon)
        topo = parse_kfd_topology(props) or {}
        sightings.append(sighting_from_raw({
            "source": "kfd",
            "adapter": "kfd",
            "kind": "soc-unified" if unified else "gpu",
            "name": None if _placeholder_name(kfd_name or None) else kfd_name,
            "arch": arch,
            "pci": pci,
            "vendor_id": props.get("vendor_id"),
            "device_id": props.get("device_id"),
            "shader_engines": topo.get("shader_engines"),
            "shader_arrays_per_engine": topo.get("shader_arrays_per_engine"),
            "compute_units_per_shader_array": topo.get(
                "compute_units_per_shader_array"),
            "enabled_cus": topo.get("enabled_cus"),
            "topology_source": "kfd" if topo else None,
            "memory_kind": "unified" if unified else (
                "shared" if apu else None),
            "class_signals": {
                "kind": "soc-unified" if unified else "gpu",
                "arch": arch,
                "kfd_local_mem_size": int(local_mem) if local_mem and local_mem.isdigit() else None,
                "uses_system_memory": (
                    True if apu or local_mem == "0" else (
                        False if local_mem is not None else None)),
                "kfd_apu": True if apu else None,
                "apu": True if apu else None,
                "unified_memory": True if unified else None,
                "soc_unified": True if unified else None,
                "memory_kind": "unified" if unified else (
                    "shared" if apu else None),
            },
        }))
    return sightings


def live_cpu_sightings():
    package = 0
    pkg_text = read_text("/sys/devices/system/cpu/cpu0/topology/physical_package_id")
    if pkg_text and pkg_text.strip().lstrip("-").isdigit():
        package = int(pkg_text.strip())
    name = None
    vendor = None
    arch = None
    cpuinfo = read_text("/proc/cpuinfo") or ""
    for line in cpuinfo.splitlines():
        low = line.lower()
        if low.startswith("model name") and not name:
            name = line.split(":", 1)[-1].strip()
        if low.startswith("vendor_id") and not vendor:
            vid = line.split(":", 1)[-1].strip()
            vendor = {"AuthenticAMD": "amd", "GenuineIntel": "intel"}.get(vid, vid)
    try:
        import platform
        arch = platform.machine()
    except Exception:
        arch = None
    ccds = []
    cpu_root = Path("/sys/devices/system/cpu")
    if cpu_root.is_dir():
        seen = set()
        for path in sorted(cpu_root.glob("cpu[0-9]*")):
            shared = read_text(path / "cache" / "index3" / "shared_cpu_list")
            if shared:
                key = shared.strip()
                if key not in seen:
                    seen.add(key)
                    ccds.append(len(ccds))
    return [sighting_from_raw({
        "source": "cpu",
        "adapter": "cpu",
        "kind": "cpu",
        "name": name,
        "vendor": vendor,
        "arch": arch,
        "isa": [arch] if arch else [],
        "cpu_package": package,
        "ccds": ccds,
        "driver": "kernel",
        "class_signals": {"kind": "cpu", "cpu_package": package},
        "status_signals": {"driver": "kernel", "hardware_present": True},
    })]


def live_adapter_sightings(*, fixtures=None):
    from adapters import detect_all
    report = detect_all(fixtures=fixtures)
    sightings = []
    for dev in report.get("devices") or []:
        adapter = dev.get("adapter")
        kind = dev.get("kind")
        vulkan_index = dev.get("index") if adapter == "vulkan" else None
        hip_index = dev.get("index") if adapter == "rocm" else None
        sightings.append(sighting_from_raw({
            "source": adapter,
            "adapter": adapter,
            "kind": kind,
            "name": dev.get("name"),
            "vendor": dev.get("vendor"),
            "arch": dev.get("arch"),
            "isa": [dev["arch"]] if dev.get("arch") else [],
            "pci": dev.get("pci"),
            "vendor_id": dev.get("vendor_id"),
            "device_id": dev.get("device_id") or dev.get("pci_device_id"),
            "hip_index": hip_index,
            "vulkan_index": vulkan_index,
            "adapter_id": dev.get("id"),
            "memory_kind": dev.get("memory_kind"),
            "unified_memory": dev.get("unified_memory"),
            "class_signals": {
                "kind": kind,
                "arch": dev.get("arch"),
                "vulkan_device_type": (
                    None if str(dev.get("device_type") or "").upper() == "APU"
                    else dev.get("device_type")),
                "memory_kind": dev.get("memory_kind"),
                "unified_memory": dev.get("unified_memory"),
                "soc_unified": dev.get("soc_unified"),
                "apu": dev.get("apu"),
                "kfd_apu": dev.get("kfd_apu") or dev.get("apu"),
            },
        }))
    return sightings, report


def collect_live(*, fixtures=None, pci_root=None, kfd_root=None,
                 drm_root=None, hwmon_root=None):
    sightings = []
    sightings.extend(live_cpu_sightings())
    sightings.extend(live_pci_sightings(pci_root or "/sys/bus/pci/devices"))
    sightings.extend(live_kfd_sightings(
        kfd_root or "/sys/class/kfd/kfd/topology/nodes"))
    adapter_sightings, detect_report = live_adapter_sightings(fixtures=fixtures)
    sightings.extend(adapter_sightings)
    devices = merge_sightings(sightings)
    attr = attribution_inventory(
        drm_root=drm_root or "/sys/class/drm",
        hwmon_root=hwmon_root or "/sys/class/hwmon",
    )
    devices = apply_attribution(devices, attr)
    devices = _stamp_devices(devices, fixture=bool(fixtures))
    return {
        "schema": "anychip.inventory.v1",
        "fixture": bool(fixtures),
        "label": FIXTURE_LABEL if fixtures else None,
        "generated": utc_now(),
        "devices": devices,
        "n_devices": len(devices),
        "detect": {
            "adapters": [a.get("adapter") for a in detect_report.get("adapters") or []],
            "walls": detect_report.get("walls") or [],
        },
        "attribution_inventory": attr.get("devices"),
        "counting_basis": devices[0]["counting_basis"] if devices else None,
        "sclk_stamp": None,
        "boundary": {
            "device": "system",
            "adapter": "inventory",
            "date": utc_now()[:10],
            "sclk_stamp": None,
        },
        "walls": [w for d in devices for w in (d.get("walls") or [])],
    }


def collect_inventory(*, fixtures=None, **live_kwargs):
    path = fixtures or os.environ.get("ANYCHIP_INVENTORY_FIXTURES")
    if path:
        payload = load_inventory_fixture(path)
        return inventory_from_fixture_payload(payload)
    return collect_live(**live_kwargs)


def diff_inventories(before, after):
    """Show devices added, removed, or whose status/class changed."""
    def index(report):
        return {
            d.get("stable_id"): d
            for d in (report.get("devices") or [])
            if d.get("stable_id")
        }
    a = index(before or {})
    b = index(after or {})
    added = [b[k] for k in b.keys() - a.keys()]
    removed = [a[k] for k in a.keys() - b.keys()]
    changed = []
    for key in sorted(a.keys() & b.keys()):
        left, right = a[key], b[key]
        delta = {}
        for field in ("status", "class", "driver", "drm_card", "hip_index"):
            if left.get(field) != right.get(field):
                delta[field] = {"before": left.get(field), "after": right.get(field)}
        if delta:
            changed.append({"stable_id": key, "changes": delta,
                            "name": right.get("name")})
    return {
        "added": [{"stable_id": d.get("stable_id"), "class": d.get("class"),
                   "status": d.get("status"), "name": d.get("name")}
                  for d in added],
        "removed": [{"stable_id": d.get("stable_id"), "class": d.get("class"),
                     "status": d.get("status"), "name": d.get("name")}
                    for d in removed],
        "changed": changed,
    }


def write_inventory(report, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")
    return path
