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

# Integrated / APU ISA ids. Classification uses these silicon ids,
# never a marketing name. gfx1151 is a unified-memory APU.
KNOWN_APU_GFX = frozenset({
    "gfx90c",
    "gfx1035",
    "gfx1036",
    "gfx1037",
    "gfx1103",
    "gfx1150",
    "gfx1151",
    "gfx1152",
})
KNOWN_UNIFIED_APU_GFX = frozenset({"gfx1151"})

# AMD PCI device ids for integrated graphics. Fixture-labelled ids
# stay out of this table; tests that need a live-looking tree write
# the real silicon id.
KNOWN_APU_PCI = frozenset({
    "1002:13c0",  # Raphael iGPU
    "1002:164e",  # Raphael iGPU
    "1002:164d",
    "1002:15bf",  # Phoenix / Hawk Point
    "1002:15c8",
    "1002:150e",  # Strix Point
    "1002:1586",  # Strix Halo
})

PENDING_GFX = frozenset({"gfx1170", "gfx1171", "gfx1172", "gfx13xx"})
PENDING_PCI = frozenset({"1002:1903", "1002:190b", "1002:190d"})


def _norm_pci(vendor_id, device_id):
    vid = str(vendor_id or "").lower().replace("0x", "")
    did = str(device_id or "").lower().replace("0x", "")
    if not vid or not did:
        return None
    return f"{vid}:{did}"


def is_apu_silicon(device):
    """True when the gfx ISA or PCI id is a known integrated/APU part."""
    device = device or {}
    arch = str(device.get("arch") or "").strip().lower()
    pci = _norm_pci(device.get("vendor_id"), device.get("device_id"))
    return arch in KNOWN_APU_GFX or (pci in KNOWN_APU_PCI if pci else False)


def is_unified_apu_silicon(device):
    device = device or {}
    arch = str(device.get("arch") or "").strip().lower()
    pci = _norm_pci(device.get("vendor_id"), device.get("device_id"))
    return arch in KNOWN_UNIFIED_APU_GFX or pci == "1002:1586"


def gfx_from_kfd_target(value):
    """Decode KFD gfx_target_version (120001 -> gfx1201)."""
    text = str(value or "").strip()
    if not text.isdigit():
        return None
    number = int(text)
    major = number // 10000
    minor = (number // 100) % 100
    step = number % 100
    if major <= 0:
        return None
    return f"gfx{major}{minor:x}{step:x}"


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
