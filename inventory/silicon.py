"""Silicon family labels. Unknown gfx / PCI stays 'unknown family'.

Counts and family names are never taken from a marketing name.
"""
from __future__ import annotations

KNOWN_GFX_FAMILY = {
    "gfx1201": "rdna4",
    "gfx1200": "rdna4",
    "gfx1100": "rdna3",
    "gfx1036": "rdna2",
    "gfx1010": "rdna1",
    "gfx1151": "rdna3.5",
}

PENDING_GFX = frozenset({"gfx1170", "gfx1171", "gfx1172", "gfx13xx"})
PENDING_PCI = frozenset({"1002:1903", "1002:190b", "1002:190d"})


def _norm_pci(vendor_id, device_id):
    vid = str(vendor_id or "").lower().replace("0x", "")
    did = str(device_id or "").lower().replace("0x", "")
    if not vid or not did:
        return None
    return f"{vid}:{did}"


def silicon_family(device):
    """Return family label. Unknown stays 'unknown family'."""
    device = device or {}
    arch = str(device.get("arch") or "").strip().lower()
    pci = _norm_pci(device.get("vendor_id"), device.get("device_id"))
    if arch in KNOWN_GFX_FAMILY:
        return KNOWN_GFX_FAMILY[arch]
    if arch in PENDING_GFX or (pci and pci in PENDING_PCI):
        return "unknown family"
    if arch.startswith("gfx") or pci:
        if arch and arch not in KNOWN_GFX_FAMILY:
            return "unknown family"
    if device.get("class") == "cpu":
        return device.get("family") or "cpu"
    if not arch and not pci:
        return "unknown family"
    return "unknown family"


def pending_status(device):
    device = device or {}
    arch = str(device.get("arch") or "").strip().lower()
    pci = _norm_pci(device.get("vendor_id"), device.get("device_id"))
    if arch in PENDING_GFX or (pci and pci in PENDING_PCI):
        return "seen in drivers, not verified"
    return None
