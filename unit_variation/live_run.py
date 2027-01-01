"""Live and smoke runners for Phase 9. Read-only sensors and census."""
from __future__ import annotations

from pathlib import Path

from unit_variation.census import census_device
from unit_variation.common import (
    FIXTURE_LABEL,
    READ_ONLY_RULE,
    STANDING_RULE,
    hash_serial,
    parse_float,
    parse_int,
    read_text,
    sku_id_for_device,
    utc_date,
    wall,
    write_json,
)
from unit_variation.schema import sanitize_sample
from unit_variation.stats import summarize_samples

HWMON_ROOT = Path("/sys/class/hwmon")
DRM_ROOT = Path("/sys/class/drm")


def _hwmon_nodes():
    if not HWMON_ROOT.is_dir():
        return []
    nodes = []
    for path in sorted(HWMON_ROOT.iterdir()):
        name = (read_text(path / "name") or "").strip() or path.name
        nodes.append({"path": path, "name": name})
    return nodes


def _read_hwmon_number(path):
    raw = (read_text(path) or "").strip()
    return parse_int(raw)


def read_gpu_sensors(*, drm_root=None, hwmon_root=None, attribution=None,
                     inventory=None, hip_devices=None):
    """Read clock, voltage, and power. Never writes DPM or OD nodes.

    Cross-checks hwmon, PCI, HIP index, and DRM card. On mismatch,
    records a wall 'attribution mismatch' and does not stamp a clock.
    """
    drm_root = Path(drm_root) if drm_root else DRM_ROOT
    hwmon_root = Path(hwmon_root) if hwmon_root else HWMON_ROOT
    walls = []
    clock_mhz = None
    voltage_mv = None
    power_w = None
    sources = {}
    target_card = None
    target_hwmon = None

    try:
        from trust.attribution import (
            MISMATCH,
            build_inventory,
            stamp_allowed,
        )
        inventory = inventory or build_inventory(
            drm_root=str(drm_root),
            hwmon_root=str(hwmon_root),
            hip_devices=hip_devices,
        )
        devices = inventory.get("devices") or []
        if attribution:
            ok, verdict = stamp_allowed(attribution, inventory)
            if not ok:
                walls.append(wall(
                    MISMATCH,
                    path="attribution",
                    reader="attribution"))
                return {
                    "clock_mhz": None,
                    "voltage_mv": None,
                    "power_w": None,
                    "leakage_proxy_w": None,
                    "leakage_note": MISMATCH,
                    "sources": {},
                    "walls": walls,
                    "read_only": True,
                    "attribution": verdict,
                    "stamped": False,
                }
            device = verdict.get("device") or {}
            target_card = device.get("drm_card")
            target_hwmon = device.get("hwmon")
        elif len(devices) > 1:
            walls.append(wall(
                MISMATCH,
                path="attribution",
                reader="attribution"))
            return {
                "clock_mhz": None,
                "voltage_mv": None,
                "power_w": None,
                "leakage_proxy_w": None,
                "leakage_note": (
                    "attribution mismatch: multiple devices and no "
                    "hwmon/PCI/HIP/DRM claim; refusing to stamp"
                ),
                "sources": {},
                "walls": walls,
                "read_only": True,
                "attribution": {
                    "status": "wall",
                    "reason": MISMATCH,
                    "detail": "multiple devices, no attribution claim",
                },
                "stamped": False,
            }
        elif len(devices) == 1:
            target_card = devices[0].get("drm_card")
            target_hwmon = devices[0].get("hwmon")
    except Exception:
        inventory = None

    if drm_root.is_dir():
        for card in sorted(drm_root.iterdir()):
            if not card.name.startswith("card") or not card.name[4:].isdigit():
                continue
            if target_card and card.name != target_card:
                continue
            dpm = read_text(card / "device" / "pp_dpm_sclk")
            if dpm:
                current = None
                for line in dpm.splitlines():
                    if "*" in line:
                        # e.g. "1: 2400Mhz *"
                        digits = "".join(
                            ch if ch.isdigit() or ch == "." else " "
                            for ch in line.split(":")[-1]
                        ).split()
                        if digits:
                            current = parse_float(digits[0])
                            break
                if current is not None:
                    clock_mhz = current
                    sources["clock"] = str(card / "device" / "pp_dpm_sclk")
                    break
    else:
        walls.append(wall(
            "DRM sysfs not readable for clock",
            path=str(drm_root), reader="drm_sysfs"))

    if hwmon_root.is_dir():
        for node in sorted(hwmon_root.iterdir()):
            if target_hwmon and node.name != target_hwmon:
                continue
            if voltage_mv is None:
                for child in sorted(node.glob("in*_input")):
                    raw = _read_hwmon_number(child)
                    if raw is not None:
                        voltage_mv = raw
                        sources["voltage"] = str(child)
                        break
            if power_w is None:
                for fname in ("power1_average", "power1_input"):
                    raw = _read_hwmon_number(node / fname)
                    if raw is not None:
                        power_w = raw / 1e6
                        sources["power"] = str(node / fname)
                        break
            if voltage_mv is not None and power_w is not None:
                break
    else:
        walls.append(wall(
            "hwmon not readable for voltage/power",
            path=str(hwmon_root), reader="hwmon"))

    if clock_mhz is None:
        walls.append(wall(
            "GPU clock not readable from pp_dpm_sclk",
            path="pp_dpm_sclk", reader="drm_sysfs"))
    if voltage_mv is None:
        walls.append(wall(
            "GPU voltage sensor not readable; fallback would be a "
            "labelled hwmon in*_input if present",
            path="hwmon in*_input", reader="hwmon"))
    if power_w is None:
        walls.append(wall(
            "GPU power sensor not readable; leakage proxy needs power "
            "at the observed clock/voltage",
            path="hwmon power1_average", reader="hwmon"))

    leakage = None
    leakage_note = (
        "leakage proxy is power at the observed clock and voltage; "
        "clocks and voltages were not changed"
    )
    if power_w is not None and clock_mhz is not None:
        leakage = power_w
    elif power_w is None:
        leakage_note = (
            "leakage proxy unread: power sensor missing. Wall recorded."
        )

    return {
        "clock_mhz": clock_mhz,
        "voltage_mv": voltage_mv,
        "power_w": power_w,
        "leakage_proxy_w": leakage,
        "leakage_note": leakage_note,
        "sources": sources,
        "walls": walls,
        "read_only": True,
        "stamped": clock_mhz is not None,
        "attribution_card": target_card,
        "attribution_hwmon": target_hwmon,
    }


def read_cpu_sensors(*, sys_cpu_root="/sys/devices/system/cpu",
                     hwmon_root=None):
    walls = []
    clock_mhz = None
    voltage_mv = None
    power_w = None
    sources = {}
    khz = read_text(Path(sys_cpu_root) / "cpu0" / "cpufreq" / "scaling_cur_freq")
    if khz and khz.strip().isdigit():
        clock_mhz = int(khz.strip()) / 1000.0
        sources["clock"] = str(
            Path(sys_cpu_root) / "cpu0" / "cpufreq" / "scaling_cur_freq")
    else:
        walls.append(wall(
            "CPU scaling_cur_freq not readable",
            path="scaling_cur_freq", reader="cpu_sysfs"))
        cpuinfo = read_text("/proc/cpuinfo") or ""
        for line in cpuinfo.splitlines():
            if line.lower().startswith("cpu mhz"):
                clock_mhz = parse_float(line.split(":", 1)[-1])
                sources["clock"] = "/proc/cpuinfo cpu MHz"
                break
        if clock_mhz is None:
            walls.append(wall(
                "CPU MHz fallback from cpuinfo also unread",
                path="/proc/cpuinfo", reader="cpuinfo"))

    hwmon_root = Path(hwmon_root) if hwmon_root else HWMON_ROOT
    if hwmon_root.is_dir():
        for node in sorted(hwmon_root.iterdir()):
            if voltage_mv is None:
                for child in sorted(node.glob("in*_input")):
                    raw = _read_hwmon_number(child)
                    if raw is not None:
                        voltage_mv = raw
                        sources["voltage"] = str(child)
                        break
    if voltage_mv is None:
        walls.append(wall(
            "CPU voltage sensor not readable",
            path="hwmon in*_input", reader="hwmon"))

    energy = Path("/sys/class/powercap/intel-rapl:0/energy_uj")
    if not energy.is_file():
        walls.append(wall(
            "CPU package power counter not readable; leakage proxy needs "
            "power at the observed clock/voltage",
            path=str(energy), reader="rapl"))
    else:
        walls.append(wall(
            "RAPL energy is a counter, not an instantaneous watt reading; "
            "leakage proxy left unread rather than derived here",
            path=str(energy), reader="rapl"))

    return {
        "clock_mhz": clock_mhz,
        "voltage_mv": voltage_mv,
        "power_w": power_w,
        "leakage_proxy_w": None,
        "leakage_note": (
            "CPU leakage proxy unread unless a watt sensor is present"
        ),
        "sources": sources,
        "walls": walls,
        "read_only": True,
    }


def _stack_pin():
    lock_rocm = None
    lock_driver = None
    try:
        from unit_variation.common import read_json, repo_root
        lock = read_json(repo_root() / "upstream.lock.json")
        lock_rocm = (lock.get("rocm") or {}).get("version")
        lock_driver = (lock.get("rocm") or {}).get("driver")
        kernel = (lock.get("host") or {}).get("kernel")
    except (OSError, ValueError, KeyError):
        kernel = None
    return {
        "rocm": lock_rocm,
        "driver": lock_driver,
        "clang": None,
        "kernel": kernel,
        "lock": "upstream.lock.json",
    }


def build_live_sample(device, *, smoke=False, fixture_payload=None):
    sku_id = sku_id_for_device(device)
    kind_cpu = sku_id == "ryzen-9-9900x3d"
    if fixture_payload:
        census = census_device(
            device,
            rocminfo_text=fixture_payload.get("rocminfo"),
            kfd_root=fixture_payload.get("kfd_root"),
            drm_root=fixture_payload.get("drm_root"),
            vulkaninfo_text=fixture_payload.get("vulkaninfo"),
            cpuinfo_text=fixture_payload.get("cpuinfo"),
            sys_cpu_root=fixture_payload.get("sys_cpu_root"),
            live=False,
        )
        sensors = fixture_payload.get("sensors") or {}
        sample_id = fixture_payload.get("sample_id") or f"fixture-{sku_id}"
        origin = fixture_payload.get("origin") or "owner"
        board_vendor = fixture_payload.get("board_vendor")
        bios = fixture_payload.get("bios_version") or census.get("bios_version")
        serial_hash = (
            fixture_payload.get("serial_hash") or census.get("serial_hash"))
        fixture = True
    else:
        census = census_device(device, live=True)
        if kind_cpu:
            sensors = read_cpu_sensors()
        else:
            sensors = read_gpu_sensors()
        sample_id = f"live-{sku_id}-{utc_date()}"
        origin = "owner"
        board_vendor = None
        bios = census.get("bios_version")
        serial_hash = census.get("serial_hash")
        fixture = False

    measurements = {
        "clock_mhz": sensors.get("clock_mhz"),
        "voltage_mv": sensors.get("voltage_mv"),
        "leakage_proxy_w": sensors.get("leakage_proxy_w"),
        "leakage_proxy": {
            "power_w": sensors.get("power_w", sensors.get("leakage_proxy_w")),
            "clock_mhz": sensors.get("clock_mhz"),
            "voltage_mv": sensors.get("voltage_mv"),
            "note": sensors.get("leakage_note"),
        },
        "throughput": sensors.get("throughput") or {
            "value": None,
            "unit": None,
            "kind": None,
        },
    }
    raw = {
        "schema": 1,
        "sample_id": sample_id,
        "serial_hash": serial_hash,
        "sku_id": sku_id,
        "board_vendor": board_vendor,
        "bios_version": bios,
        "stack_pin": _stack_pin(),
        "origin": origin,
        "measurements": measurements,
        "census": census,
        "fixture": fixture,
        "label": FIXTURE_LABEL if fixture else None,
        "smoke": bool(smoke),
        "read_only": True,
        "read_only_rule": READ_ONLY_RULE,
        "standing_rule": STANDING_RULE,
        "sensor_walls": sensors.get("walls") or [],
    }
    if fixture_payload and fixture_payload.get("serial"):
        raw["serial"] = fixture_payload.get("serial")
    sample = sanitize_sample(raw)
    sample["census"] = census
    sample["sensor_walls"] = sensors.get("walls") or []
    sample["smoke"] = bool(smoke)
    sample["read_only"] = True
    return sample


def run_live(device="gfx1201", *, out_dir=None, smoke=False, samples=None):
    sku_id = sku_id_for_device(device)
    sample = build_live_sample(device, smoke=smoke)
    bundle_samples = list(samples or [])
    bundle_samples.append(sample)
    stats = summarize_samples(bundle_samples, sku_id=sku_id)
    bundle = {
        "schema": 1,
        "sku_id": sku_id,
        "device": device,
        "smoke": bool(smoke),
        "fixture": False,
        "read_only": True,
        "read_only_rule": READ_ONLY_RULE,
        "standing_rule": STANDING_RULE,
        "samples": bundle_samples,
        "stats": stats,
        "census": sample.get("census"),
        "live_command": (
            f"python3 -m unit_variation live --device {device} "
            "--out samples/records"
        ),
    }
    if out_dir:
        path = Path(out_dir) / f"{sku_id}.json"
        write_json(path, bundle)
        bundle["written"] = str(path)
    return bundle


def run_smoke(device="gfx1201", *, out_dir=None):
    return run_live(device, out_dir=out_dir, smoke=True)
