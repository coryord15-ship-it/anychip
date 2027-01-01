"""Shared record, sysfs, and fixture helpers for Phase 8 platform probes."""
from __future__ import annotations

import json
import math
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

FAMILIES = (
    "pcie_dma",
    "nvme_usb4",
    "power_transients",
    "thermals",
    "error_recovery",
    "perf_per_watt",
)
FAMILY_TITLES = {
    "pcie_dma": "PCIe / DMA bandwidth and latency",
    "nvme_usb4": "NVMe and USB4 throughput",
    "power_transients": "Power transients, idle draw, ramp",
    "thermals": "Thermals and throttle behavior",
    "error_recovery": "Error and recovery",
    "perf_per_watt": "Performance per watt per format",
}
RESULT_STATUSES = ("ok", "wall", "crash", "hang", "timeout")
BOUNDARY_KEYS = ("device", "driver", "rocm", "clang", "shape", "date")
FIXTURE_LABEL = "FIXTURE DATA - not a real measurement"
RECORDS_DIR = "probes/records"
UNMEASURED_NOTE = (
    "No live Phase 8 platform record for this row. Left UNVERIFIED. "
    "Live run is the owner's step."
)
CONNECTOR_NOTE = (
    "Owner rig: ASRock RX 9070 XT Taichi with a 12V-2x6 connector. "
    "Millisecond-scale power transients are relevant to connector stress "
    "only when the sensor's recorded update interval is itself "
    "millisecond-scale. A slower sensor is never reported as ms-scale."
)
PMLOG_NOTE = (
    "On the owner's Windows driver, ADL PMLog sensor 23 (power) was not "
    "exposed on the RX 9070 XT. Linux hwmon may differ; the live run "
    "records whichever power nodes are actually present."
)
HANG_REPRO_NOTE = (
    "grep of this tree found no hipMemcpy2DAsync hang repro. Destructive "
    "or hang tests stay behind --allow-destructive (default off)."
)
DESTRUCTIVE_WARNING = (
    "WARNING: --allow-destructive can hang the GPU, trigger a driver "
    "reset, or require a reboot. Default is off. Do not pass this flag "
    "unless you accept that risk."
)

LIVE_COMMANDS = {
    "pcie_dma": (
        "python3 -m platform_probes live --family pcie_dma "
        "--device gfx1201 --out probes/records"
    ),
    "nvme_usb4": (
        "python3 -m platform_probes live --family nvme_usb4 "
        "--device gfx1201 --out probes/records"
    ),
    "power_transients": (
        "python3 -m platform_probes live --family power_transients "
        "--device gfx1201 --out probes/records"
    ),
    "thermals": (
        "python3 -m platform_probes live --family thermals "
        "--device gfx1201 --out probes/records"
    ),
    "error_recovery": (
        "python3 -m platform_probes live --family error_recovery "
        "--device gfx1201 --out probes/records"
    ),
    "perf_per_watt": (
        "python3 -m platform_probes live --family perf_per_watt "
        "--device gfx1201 --out probes/records"
    ),
}

ROOT_CANDIDATES = (
    Path(__file__).resolve().parent.parent,
    Path.cwd(),
)

# PCIe unidirectional payload bandwidth per lane after encoding.
# Gen1/Gen2 use 8b/10b; Gen3+ use 128b/130b. These are theoretical
# ceilings derived from the negotiated link, never a measured DMA rate.
_PCIE_MB_S_PER_LANE = {
    2.5: 250.0,
    5.0: 500.0,
    8.0: 8000.0 * (128.0 / 130.0) / 8.0,
    16.0: 16000.0 * (128.0 / 130.0) / 8.0,
    32.0: 32000.0 * (128.0 / 130.0) / 8.0,
    64.0: 64000.0 * (128.0 / 130.0) / 8.0,
}

_GT_RE = re.compile(r"([0-9]+(?:\.[0-9]+)?)\s*GT/s", re.I)
_WIDTH_RE = re.compile(r"x?\s*([0-9]+)", re.I)


def utc_now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_date():
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    for cand in ROOT_CANDIDATES:
        if (cand / "specs" / "index.json").is_file():
            return cand
    return Path(__file__).resolve().parent.parent


def read_text(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read()
    except OSError:
        return None


def read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, sort_keys=True)
        fh.write("\n")
    os.replace(tmp, path)


def boundary(**kwargs):
    rec = {key: kwargs.get(key) for key in BOUNDARY_KEYS}
    extra = kwargs.get("extra") or {}
    rec.update(extra)
    if kwargs.get("source_record") is not None:
        rec["source_record"] = kwargs.get("source_record")
    return rec


def require_boundary(rec):
    missing = [key for key in BOUNDARY_KEYS if key not in (rec or {})]
    if missing:
        raise ValueError("boundary missing " + ", ".join(missing))
    return rec


def is_fixture_blob(data):
    if not isinstance(data, dict):
        return False
    if data.get("fixture") is True:
        return True
    label = str(data.get("label") or "")
    return "FIXTURE DATA" in label


def assert_not_blocked(obj, path="record"):
    blob = json.dumps(obj, default=str)
    if "BLOCKED" in blob:
        raise ValueError(f"BLOCKED leaked into {path}")
    status = obj.get("status") if isinstance(obj, dict) else None
    if status == "BLOCKED":
        raise ValueError(f"BLOCKED status in {path}")
    return obj


def wall_record(family, reason, *, device=None, sku_id=None, fixture=False,
                live_command=None, extra=None):
    rec = {
        "schema": 1,
        "family": family,
        "status": "wall",
        "wall_reason": reason,
        "fixture": bool(fixture),
        "label": FIXTURE_LABEL if fixture else None,
        "sku_id": sku_id,
        "device": device,
        "kind": "capability",
        "metrics": {},
        "live_command": live_command or LIVE_COMMANDS.get(family),
        "boundary": boundary(
            device=device, date=utc_date(),
            shape=family, source_record=None),
        "evidence": None,
        "note": reason,
    }
    if extra:
        rec.update(extra)
    return assert_not_blocked(rec, family)


def ok_record(family, metrics, *, device=None, sku_id=None, fixture=False,
              kind="platform_probe", evidence=None, note=None,
              boundary_fields=None, live_command=None, extra=None):
    rec = {
        "schema": 1,
        "family": family,
        "status": "ok",
        "wall_reason": None,
        "fixture": bool(fixture),
        "label": FIXTURE_LABEL if fixture else None,
        "sku_id": sku_id,
        "device": device,
        "kind": kind,
        "metrics": metrics or {},
        "live_command": live_command or LIVE_COMMANDS.get(family),
        "boundary": boundary_fields or boundary(
            device=device, date=utc_date(), shape=family),
        "evidence": evidence,
        "note": note,
    }
    if extra:
        rec.update(extra)
    require_boundary(rec["boundary"])
    return assert_not_blocked(rec, family)


def which(name):
    from shutil import which as _which
    return _which(name)


def run_cmd(argv, timeout=60, env=None):
    import subprocess
    try:
        proc = subprocess.run(
            argv, capture_output=True, text=True, timeout=timeout, env=env)
        return proc.returncode, proc.stdout or "", proc.stderr or ""
    except FileNotFoundError:
        return 127, "", f"{argv[0]}: not found"
    except subprocess.TimeoutExpired:
        return 124, "", f"{argv[0]}: timeout after {timeout}s"


def records_path_for(sku_id, root=None):
    root = Path(root) if root else repo_root()
    env = os.environ.get("ANYCHIP_PLATFORM_PROBE_RECORDS")
    if env:
        cand = Path(env)
        if cand.is_dir():
            return cand / f"platform-{sku_id}.json"
        return cand
    return root / RECORDS_DIR / f"platform-{sku_id}.json"


def load_records(sku_id, *, root=None, path=None):
    path = Path(path) if path else records_path_for(sku_id, root=root)
    if not path.is_file():
        return None
    data = read_json(path)
    assert_not_blocked(data, str(path))
    return data


def sku_id_for_device(device):
    needle = str(device or "").strip().lower()
    mapping = {
        "gfx1201": "rx-9070-xt",
        "rx-9070-xt": "rx-9070-xt",
        "9070xt": "rx-9070-xt",
        "gfx1010": "rx-5700-xt",
        "rx-5700-xt": "rx-5700-xt",
        "5700xt": "rx-5700-xt",
        "9900x3d": "ryzen-9-9900x3d",
        "ryzen-9-9900x3d": "ryzen-9-9900x3d",
    }
    return mapping.get(needle, needle)


def parse_gt_s(text):
    match = _GT_RE.search(text or "")
    if not match:
        return None
    return float(match.group(1))


def parse_link_width(text):
    if text is None:
        return None
    raw = str(text).strip()
    if not raw:
        return None
    match = _WIDTH_RE.search(raw)
    if not match:
        return None
    return int(match.group(1))


def theoretical_pcie_gbs(gt_s, width):
    """Theoretical unidirectional GB/s from negotiated GT/s and width.

    Returns None when gen or width is missing. This is not a measurement.
    """
    if gt_s is None or width is None:
        return None
    per_lane = None
    for key, value in _PCIE_MB_S_PER_LANE.items():
        if abs(float(gt_s) - key) < 0.05:
            per_lane = value
            break
    if per_lane is None:
        return None
    return (per_lane * int(width)) / 1000.0


def list_pci_devices(sysfs_root="/sys/bus/pci/devices"):
    root = Path(sysfs_root)
    if not root.is_dir():
        return []
    rows = []
    for path in sorted(root.iterdir()):
        vendor = (read_text(path / "vendor") or "").strip()
        device = (read_text(path / "device") or "").strip()
        klass = (read_text(path / "class") or "").strip()
        rows.append({
            "bdf": path.name,
            "vendor": vendor,
            "device": device,
            "class": klass,
            "current_link_speed": (read_text(path / "current_link_speed")
                                   or "").strip() or None,
            "current_link_width": (read_text(path / "current_link_width")
                                   or "").strip() or None,
            "max_link_speed": (read_text(path / "max_link_speed")
                               or "").strip() or None,
            "max_link_width": (read_text(path / "max_link_width")
                               or "").strip() or None,
        })
    return rows


def amd_gpu_pci_rows(devices=None):
    devices = devices if devices is not None else list_pci_devices()
    out = []
    for row in devices:
        vendor = (row.get("vendor") or "").lower()
        klass = (row.get("class") or "").lower()
        if vendor in ("0x1002", "1002") and klass.startswith("0x03"):
            out.append(row)
    return out


def parse_lspci_link(text):
    """Parse LnkSta / LnkCap speed and width from lspci -vv text."""
    rows = []
    current = None
    for line in (text or "").splitlines():
        if line and not line[0].isspace() and ":" in line:
            if current:
                rows.append(current)
            current = {"header": line.strip(), "lnk_sta": None, "lnk_cap": None}
            continue
        if current is None:
            continue
        stripped = line.strip()
        if stripped.startswith("LnkSta:"):
            current["lnk_sta"] = stripped
        elif stripped.startswith("LnkCap:"):
            current["lnk_cap"] = stripped
    if current:
        rows.append(current)
    return rows


def hwmon_nodes(sysfs_root="/sys/class/hwmon"):
    root = Path(sysfs_root)
    if not root.is_dir():
        return []
    nodes = []
    for path in sorted(root.iterdir()):
        name = (read_text(path / "name") or "").strip() or path.name
        entry = {"path": str(path), "name": name, "temps": [], "powers": []}
        for child in sorted(path.iterdir()):
            fname = child.name
            if fname.startswith("temp") and fname.endswith("_input"):
                idx = fname[len("temp"):-len("_input")]
                label = (read_text(path / f"temp{idx}_label") or "").strip()
                raw = (read_text(child) or "").strip()
                millideg = None
                try:
                    millideg = int(raw)
                except ValueError:
                    millideg = None
                entry["temps"].append({
                    "index": idx,
                    "label": label or None,
                    "input_millicelsius": millideg,
                    "celsius": None if millideg is None else millideg / 1000.0,
                    "path": str(child),
                })
            if fname.startswith("power") and (
                    fname.endswith("_average") or fname.endswith("_input")):
                raw = (read_text(child) or "").strip()
                microwatts = None
                try:
                    microwatts = int(raw)
                except ValueError:
                    microwatts = None
                entry["powers"].append({
                    "file": fname,
                    "microwatts": microwatts,
                    "watts": None if microwatts is None else microwatts / 1e6,
                    "path": str(child),
                })
        nodes.append(entry)
    return nodes


def classify_temp_label(label):
    text = (label or "").strip().lower()
    if not text:
        return "unlabelled"
    if "junct" in text or "hotspot" in text or text in ("junction", "hotspot"):
        return "junction"
    if "mem" in text:
        return "memory"
    if "edge" in text:
        return "edge"
    return "other"


def measure_update_interval(read_fn, *, timeout_s=1.0, poll_s=0.001):
    """Observe how often a sensor value actually changes.

    Returns the measured interval in seconds, or None if the value did
    not change before timeout. Never claims a rate faster than observed.
    """
    first = read_fn()
    if first is None:
        return {
            "changed": False,
            "interval_s": None,
            "timeout_s": timeout_s,
            "poll_s": poll_s,
            "ms_scale": False,
            "note": "sensor unreadable",
        }
    t0 = time.perf_counter()
    deadline = t0 + float(timeout_s)
    samples = 1
    while time.perf_counter() < deadline:
        time.sleep(poll_s)
        samples += 1
        value = read_fn()
        if value is None:
            continue
        if value != first:
            interval = time.perf_counter() - t0
            return {
                "changed": True,
                "interval_s": interval,
                "timeout_s": timeout_s,
                "poll_s": poll_s,
                "samples": samples,
                "ms_scale": interval <= 0.002,
                "note": (
                    "observed sensor update interval; ms-scale is claimed "
                    "only when this interval is <= 0.002 s"
                ),
            }
    elapsed = time.perf_counter() - t0
    return {
        "changed": False,
        "interval_s": None,
        "lower_bound_s": elapsed,
        "timeout_s": timeout_s,
        "poll_s": poll_s,
        "samples": samples,
        "ms_scale": False,
        "note": (
            f"sensor value did not change within {elapsed:.6f} s; "
            "update interval is at least that long. Not reported as ms-scale."
        ),
    }


def parse_kv_lines(text):
    out = {}
    for line in (text or "").splitlines():
        if "=" not in line:
            continue
        key, _, value = line.partition("=")
        out[key.strip()] = value.strip()
    return out


def parse_fio_json(payload):
    """Extract read bandwidth and latency from fio JSON. No invented values."""
    if isinstance(payload, str):
        payload = json.loads(payload)
    jobs = payload.get("jobs") or []
    if not jobs:
        return None
    job = jobs[0]
    read = job.get("read") or {}
    bw_bytes = read.get("bw_bytes")
    if bw_bytes is None and read.get("bw") is not None:
        # fio bw is KiB/s
        bw_bytes = float(read["bw"]) * 1024.0
    lat_ns = None
    lat = read.get("lat_ns") or {}
    if lat.get("mean") is not None:
        lat_ns = lat.get("mean")
    iops = read.get("iops")
    return {
        "read_bw_bytes": bw_bytes,
        "read_bw_mbs": None if bw_bytes is None else float(bw_bytes) / 1e6,
        "read_iops": iops,
        "read_lat_ns_mean": lat_ns,
        "jobname": job.get("jobname"),
        "error": job.get("error"),
    }


def find_hang_repro(root=None):
    """Search the repo for an existing hipMemcpy2DAsync hang repro."""
    root = Path(root) if root else repo_root()
    hits = []
    skip = {".git", "__pycache__", ".pytest_cache"}
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in skip]
        for name in filenames:
            path = Path(dirpath) / name
            if path.suffix.lower() not in {".cpp", ".hip", ".c", ".h"}:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if "hipMemcpy2DAsync" in text or "Memcpy2DAsync" in text:
                hits.append(str(path.relative_to(root)))
    return hits


def perf_per_watt(throughput, power_w):
    """Return throughput/watt when both numbers exist and power > 0."""
    if throughput is None or power_w is None:
        return None
    try:
        throughput = float(throughput)
        power_w = float(power_w)
    except (TypeError, ValueError):
        return None
    if power_w <= 0 or math.isnan(power_w) or math.isnan(throughput):
        return None
    return throughput / power_w
