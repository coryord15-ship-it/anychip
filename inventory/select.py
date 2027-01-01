"""Resolve --device / --class / --system against a system inventory."""
from __future__ import annotations

from inventory.classify import class_matches


def _norm(value):
    return str(value).strip().lower()


def find_device(inventory, token):
    if token is None:
        return None
    needle = _norm(token)
    devices = inventory.get("devices") or []
    for dev in devices:
        aliases = [_norm(a) for a in (dev.get("aliases") or [])]
        if needle == _norm(dev.get("stable_id") or ""):
            return dev
        if needle in aliases:
            return dev
        if needle == _norm(dev.get("pci") or ""):
            return dev
        if needle == _norm(dev.get("arch") or "") and aliases.count(needle) <= 1:
            # arch alias is unique only when one device carries it
            matches = [d for d in devices if _norm(d.get("arch") or "") == needle]
            if len(matches) == 1:
                return dev
    return None


def resolve_selection(inventory, *, device=None, device_class=None,
                      system=False):
    """Return selected device records.

    --system selects every device. --class filters by class (gpu matches
    igpu, dgpu, and soc-unified). --device matches a stable id or alias.
    """
    devices = list(inventory.get("devices") or [])
    if system:
        selected = devices
    elif device_class:
        selected = [d for d in devices if class_matches(d.get("class"), device_class)]
    elif device:
        found = find_device(inventory, device)
        selected = [found] if found else []
    else:
        selected = devices
    return {
        "mode": (
            "system" if system else
            "class" if device_class else
            "device" if device else
            "all"
        ),
        "device": device,
        "class": device_class,
        "system": bool(system),
        "selected": selected,
        "n_selected": len(selected),
        "missing": bool(device) and not selected,
    }
