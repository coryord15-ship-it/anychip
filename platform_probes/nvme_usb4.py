"""NVMe and USB4 throughput. fio in safe read-only / temp-file modes only.

A raw block device is never opened for write. Default live path writes
a temporary file, then runs fio --readonly against that file. USB4 is
recorded as a wall when no USB4/Thunderbolt device is present.
"""
from __future__ import annotations

from pathlib import Path

from platform_probes.common import (
    LIVE_COMMANDS,
    boundary,
    ok_record,
    parse_fio_json,
    read_text,
    utc_date,
    wall_record,
)

FAMILY = "nvme_usb4"

SAFE_FIO_NOTE = (
    "fio runs in --readonly mode against a temporary file created for "
    "the probe. Raw device writes are refused."
)


def list_block_devices(sysfs_root="/sys/block"):
    root = Path(sysfs_root)
    if not root.is_dir():
        return []
    rows = []
    for path in sorted(root.iterdir()):
        name = path.name
        if name.startswith("loop") or name.startswith("ram"):
            continue
        rows.append({
            "name": name,
            "nvme": name.startswith("nvme"),
            "usb": _is_usb_block(path),
            "size_sectors": _int_or_none(read_text(path / "size")),
            "rotational": (read_text(path / "queue" / "rotational") or "").strip()
            or None,
        })
    return rows


def _is_usb_block(path):
    try:
        resolved = str(path.resolve())
    except OSError:
        resolved = str(path)
    return "/usb" in resolved or "/usb4" in resolved or "/thunderbolt" in resolved


def list_usb4_devices(sysfs_root="/sys/bus/thunderbolt/devices"):
    root = Path(sysfs_root)
    if not root.is_dir():
        usb4 = Path("/sys/bus/usb4/devices")
        if usb4.is_dir():
            root = usb4
        else:
            return []
    rows = []
    for path in sorted(root.iterdir()):
        rows.append({
            "name": path.name,
            "device_name": (read_text(path / "device_name") or "").strip() or None,
            "vendor_name": (read_text(path / "vendor_name") or "").strip() or None,
        })
    return rows


def _int_or_none(text):
    try:
        return int((text or "").strip())
    except ValueError:
        return None


def refuse_unsafe_fio(argv):
    """Raise if a fio argv would write a real device."""
    joined = " ".join(argv)
    if "--readonly" not in argv and "--rw=read" not in joined and "rw=read" not in joined:
        raise ValueError("fio must be read-only")
    for arg in argv:
        if arg.startswith("--filename=") or arg.startswith("filename="):
            target = arg.split("=", 1)[1]
            if target.startswith("/dev/"):
                raise ValueError(
                    "refusing fio against a raw device; use a temp file")
    return True


def score_fixture(payload, *, sku_id=None, device=None):
    payload = payload or {}
    fixture = bool(payload.get("fixture")) or (
        "FIXTURE DATA" in str(payload.get("label") or ""))
    nvme = payload.get("nvme")
    usb4 = payload.get("usb4")
    if payload.get("fio_json"):
        parsed = parse_fio_json(payload["fio_json"])
        if nvme is None and parsed:
            nvme = parsed
    if payload.get("status") == "wall" or (nvme is None and usb4 is None
                                           and not payload.get("blocks")):
        return wall_record(
            FAMILY,
            payload.get("wall_reason") or "no NVMe or USB4 samples",
            device=device or payload.get("device"),
            sku_id=sku_id or payload.get("sku_id"),
            fixture=fixture,
        )
    metrics = {
        "blocks": payload.get("blocks") or [],
        "usb4_devices": payload.get("usb4_devices") or [],
        "nvme": nvme,
        "usb4": usb4,
        "fio_mode": payload.get("fio_mode") or "readonly-tempfile",
        "safe_mode": True,
    }
    b = payload.get("boundary") or boundary(
        device=device or payload.get("device"),
        driver=payload.get("driver"),
        rocm=payload.get("rocm"),
        clang=payload.get("clang"),
        shape=payload.get("shape") or "fio-readonly-tempfile",
        date=payload.get("date") or utc_date(),
        source_record=payload.get("source_record"),
    )
    return ok_record(
        FAMILY, metrics,
        device=device or payload.get("device"),
        sku_id=sku_id or payload.get("sku_id"),
        fixture=fixture,
        kind="storage_throughput",
        evidence=payload.get("evidence") or payload.get("source_record"),
        note=payload.get("note") or SAFE_FIO_NOTE,
        boundary_fields=b,
        live_command=LIVE_COMMANDS[FAMILY],
    )


def census_host():
    return {
        "blocks": list_block_devices(),
        "usb4_devices": list_usb4_devices(),
    }


def live_command():
    return LIVE_COMMANDS[FAMILY]
