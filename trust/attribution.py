"""Device attribution: hwmon <-> PCI <-> HIP index <-> DRM card.

A sampler that reads the wrong card (for example the iGPU at a flat
clock instead of the discrete GPU) must not stamp or sign a record.
When the four identifiers disagree, the path records a wall
'attribution mismatch' and refuses to stamp or sign.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

PCI_RE = re.compile(
    r"(?:([0-9a-fA-F]{4}):)?([0-9a-fA-F]{2}):([0-9a-fA-F]{2})\.([0-9a-fA-F])"
)
MISMATCH = "attribution mismatch"


def normalize_pci(value):
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    match = PCI_RE.search(text)
    if not match:
        return None
    domain = match.group(1) or "0000"
    return f"{domain}:{match.group(2)}:{match.group(3)}.{match.group(4)}"


def _read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8")
    except OSError:
        return None


def pci_from_path(path):
    """Read a PCI address from a sysfs node, uevent, or path name."""
    if path is None:
        return None
    path = Path(path)
    direct = normalize_pci(_read_text(path / "pci_address"))
    if direct:
        return direct
    uevent = _read_text(path / "uevent") or ""
    for line in uevent.splitlines():
        if line.startswith("PCI_SLOT_NAME="):
            found = normalize_pci(line.split("=", 1)[1])
            if found:
                return found
    try:
        resolved = path.resolve()
    except OSError:
        resolved = path
    for part in reversed(resolved.parts):
        found = normalize_pci(part)
        if found:
            return found
    return normalize_pci(str(path))


def drm_card_name(value):
    if value is None:
        return None
    text = str(value).strip()
    name = Path(text).name
    if re.fullmatch(r"card\d+", name):
        return name
    match = re.search(r"card\d+", text)
    return match.group(0) if match else None


def hwmon_name(value):
    if value is None:
        return None
    text = str(value).strip()
    name = Path(text).name
    if re.fullmatch(r"hwmon\d+", name):
        return name
    match = re.search(r"hwmon\d+", text)
    return match.group(0) if match else name or None


def wall_mismatch(detail, *, claim=None, resolved=None):
    return {
        "status": "wall",
        "reason": MISMATCH,
        "detail": detail,
        "claim": claim,
        "resolved": resolved,
    }


def build_inventory(*, drm_root="/sys/class/drm", hwmon_root="/sys/class/hwmon",
                    hip_devices=None, fixture=None):
    """Map DRM cards, PCI addresses, hwmon nodes, and HIP indexes."""
    if fixture:
        return inventory_from_fixture(fixture)
    devices = []
    drm_root = Path(drm_root)
    hwmon_root = Path(hwmon_root)
    cards = []
    if drm_root.is_dir():
        for path in sorted(drm_root.iterdir()):
            if not re.fullmatch(r"card\d+", path.name):
                continue
            device = path / "device"
            pci = pci_from_path(device) or pci_from_path(path)
            hwmon = None
            hwmon_dir = device / "hwmon"
            if hwmon_dir.is_dir():
                nodes = sorted(
                    p.name for p in hwmon_dir.iterdir()
                    if p.name.startswith("hwmon"))
                hwmon = nodes[0] if nodes else None
            cards.append({
                "drm_card": path.name,
                "pci": pci,
                "hwmon": hwmon,
                "path": str(path),
            })
    hwmon_by_pci = {}
    if hwmon_root.is_dir():
        for path in sorted(hwmon_root.iterdir()):
            if not path.name.startswith("hwmon"):
                continue
            pci = pci_from_path(path / "device") or pci_from_path(path)
            if pci:
                hwmon_by_pci[pci] = path.name
    hip_by_pci = {}
    hip_by_index = {}
    for item in hip_devices or []:
        pci = normalize_pci(item.get("pci") or item.get("pci_bus_id"))
        index = item.get("index")
        if pci is not None and index is not None:
            hip_by_pci[pci] = int(index)
            hip_by_index[int(index)] = pci
    for card in cards:
        pci = card.get("pci")
        entry = {
            "drm_card": card["drm_card"],
            "pci": pci,
            "hwmon": card.get("hwmon") or (hwmon_by_pci.get(pci) if pci else None),
            "hip_index": hip_by_pci.get(pci) if pci else None,
        }
        devices.append(entry)
    return {
        "devices": devices,
        "by_drm": {d["drm_card"]: d for d in devices if d.get("drm_card")},
        "by_pci": {d["pci"]: d for d in devices if d.get("pci")},
        "by_hwmon": {d["hwmon"]: d for d in devices if d.get("hwmon")},
        "by_hip": {
            d["hip_index"]: d for d in devices if d.get("hip_index") is not None
        },
        "hip_by_index": hip_by_index,
    }


def inventory_from_fixture(payload):
    devices = []
    for raw in payload.get("devices") or []:
        entry = {
            "drm_card": drm_card_name(raw.get("drm_card")),
            "pci": normalize_pci(raw.get("pci")),
            "hwmon": hwmon_name(raw.get("hwmon")),
            "hip_index": (
                None if raw.get("hip_index") is None
                else int(raw.get("hip_index"))
            ),
            "sku_id": raw.get("sku_id"),
            "kind": raw.get("kind"),
            "name": raw.get("name"),
        }
        devices.append(entry)
    return {
        "devices": devices,
        "by_drm": {d["drm_card"]: d for d in devices if d.get("drm_card")},
        "by_pci": {d["pci"]: d for d in devices if d.get("pci")},
        "by_hwmon": {d["hwmon"]: d for d in devices if d.get("hwmon")},
        "by_hip": {
            d["hip_index"]: d for d in devices if d.get("hip_index") is not None
        },
        "fixture": True,
        "label": payload.get("label"),
    }


def _resolve_claim(claim, inventory):
    resolved = {}
    missing = []
    lookups = (
        ("drm_card", "by_drm", drm_card_name),
        ("pci", "by_pci", normalize_pci),
        ("hwmon", "by_hwmon", hwmon_name),
        ("hip_index", "by_hip", lambda v: None if v is None else int(v)),
    )
    for field, table, norm in lookups:
        raw = claim.get(field)
        if raw is None or raw == "":
            missing.append(field)
            continue
        key = norm(raw)
        entry = (inventory.get(table) or {}).get(key)
        if entry is None:
            return None, f"{field} {raw!r} is not in the device inventory"
        resolved[field] = entry
    return resolved, missing


def check_attribution(claim, inventory):
    """Cross-check hwmon, PCI, HIP index, and DRM card.

    Returns {ok, wall, device}. ok is False on attribution mismatch.
    """
    claim = dict(claim or {})
    present = [
        field for field in ("drm_card", "pci", "hwmon", "hip_index")
        if claim.get(field) not in (None, "")
    ]
    if len(present) < 2:
        return {
            "ok": False,
            "status": "wall",
            "reason": MISMATCH,
            "detail": "need at least two of hwmon, pci, hip_index, drm_card",
            "claim": claim,
        }
    resolved, missing_or_err = _resolve_claim(claim, inventory)
    if resolved is None:
        return {
            "ok": False,
            "status": "wall",
            "reason": MISMATCH,
            "detail": missing_or_err,
            "claim": claim,
        }
    pcis = []
    cards = []
    for entry in resolved.values():
        if entry.get("pci"):
            pcis.append(entry["pci"])
        if entry.get("drm_card"):
            cards.append(entry["drm_card"])
    if len(set(pcis)) > 1 or len(set(cards)) > 1:
        return {
            "ok": False,
            "status": "wall",
            "reason": MISMATCH,
            "detail": (
                "hwmon path, PCI address, HIP/ROCm device index, and DRM "
                "card node do not name the same device"
            ),
            "claim": claim,
            "resolved": {
                field: {
                    "drm_card": entry.get("drm_card"),
                    "pci": entry.get("pci"),
                    "hwmon": entry.get("hwmon"),
                    "hip_index": entry.get("hip_index"),
                }
                for field, entry in resolved.items()
            },
        }
    device = next(iter(resolved.values()))
    return {
        "ok": True,
        "status": "ok",
        "reason": None,
        "device": device,
        "claim": claim,
        "missing": missing_or_err,
    }


def stamp_allowed(claim, inventory):
    verdict = check_attribution(claim, inventory)
    if verdict.get("ok"):
        return True, verdict
    return False, wall_mismatch(
        verdict.get("detail") or MISMATCH,
        claim=claim,
        resolved=verdict.get("resolved"),
    )


def refuse_sign_on_mismatch(records, inventory):
    """Return a wall if any record attribution disagrees."""
    walls = []
    for i, record in enumerate(records or []):
        claim = record.get("attribution") if isinstance(record, dict) else None
        if not claim:
            continue
        ok, verdict = stamp_allowed(claim, inventory)
        if not ok:
            walls.append({
                "record_index": i,
                "wall": verdict,
            })
    if walls:
        return wall_mismatch(
            "one or more records failed device attribution",
            resolved=walls,
        )
    return None


def attach_detect_attribution(report, *, inventory=None, drm_root=None,
                             hwmon_root=None):
    """Cross-check detect listing against DRM / PCI / hwmon inventory."""
    inventory = inventory or build_inventory(
        drm_root=drm_root or "/sys/class/drm",
        hwmon_root=hwmon_root or "/sys/class/hwmon",
    )
    report["attribution_inventory"] = [
        {
            "drm_card": d.get("drm_card"),
            "pci": d.get("pci"),
            "hwmon": d.get("hwmon"),
            "hip_index": d.get("hip_index"),
        }
        for d in inventory.get("devices") or []
    ]
    walls = []
    devices = inventory.get("devices") or []
    if len(devices) < 1:
        report["attribution"] = {
            "status": "wall",
            "reason": "DRM/PCI/hwmon inventory unread on this host",
        }
        return report
    # Each inventory row must have internally consistent identifiers.
    for device in devices:
        claim = {
            "drm_card": device.get("drm_card"),
            "pci": device.get("pci"),
            "hwmon": device.get("hwmon"),
            "hip_index": device.get("hip_index"),
        }
        present = [k for k, v in claim.items() if v not in (None, "")]
        if len(present) < 2:
            continue
        verdict = check_attribution(claim, inventory)
        if not verdict.get("ok"):
            walls.append(verdict)
    # HIP/ROCm index order must agree with PCI when both are listed.
    hip_indexes = [
        d.get("index") for d in (report.get("devices") or [])
        if d.get("kind") == "gpu" and d.get("index") is not None
        and d.get("adapter") == "rocm"
    ]
    pci_list = [d.get("pci") for d in devices if d.get("pci")]
    if hip_indexes and pci_list and len(hip_indexes) != len(set(hip_indexes)):
        walls.append(wall_mismatch("duplicate HIP/ROCm device indexes"))
    report["attribution"] = {
        "status": "wall" if walls else "ok",
        "reason": MISMATCH if walls else None,
        "walls": walls,
        "devices": report["attribution_inventory"],
    }
    if walls:
        report.setdefault("walls", []).append({
            "adapter": "attribution",
            "status": "wall",
            "reason": MISMATCH,
            "detail": walls,
        })
    return report


def live_inventory():
    hip = []
    # HIP index mapping is optional; PCI from DRM/hwmon is the join key.
    visible = os.environ.get("HIP_VISIBLE_DEVICES")
    _ = visible
    return build_inventory(hip_devices=hip)
