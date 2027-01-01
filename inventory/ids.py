"""Stable device IDs: PCI address + vendor/device IDs, or CPU package/CCD."""
from __future__ import annotations

from trust.attribution import normalize_pci


def normalize_hex_id(value):
    if value is None or value == "":
        return None
    text = str(value).strip().lower()
    if text.startswith("0x"):
        text = text[2:]
    return text or None


def pci_stable_id(pci, vendor_id=None, device_id=None):
    pci_n = normalize_pci(pci)
    if not pci_n:
        return None
    vid = normalize_hex_id(vendor_id) or "unknown"
    did = normalize_hex_id(device_id) or "unknown"
    return f"pci:{pci_n}:{vid}:{did}"


def platform_stable_id(path):
    if not path:
        return None
    text = str(path).strip()
    if not text:
        return None
    return f"platform:{text}"


def cpu_stable_id(package=0, ccd=None):
    package = 0 if package is None else int(package)
    if ccd is None:
        return f"cpu:package:{package}"
    return f"cpu:package:{package}:ccd:{int(ccd)}"


def stable_id_for(sighting):
    """Join key for one sighting. Name is never part of the ID."""
    sighting = sighting or {}
    kind = (sighting.get("kind") or "").lower()
    if kind == "cpu" or sighting.get("cpu_package") is not None:
        return cpu_stable_id(
            sighting.get("cpu_package", 0),
            sighting.get("ccd"),
        )
    pci_id = pci_stable_id(
        sighting.get("pci"),
        sighting.get("vendor_id"),
        sighting.get("device_id") or sighting.get("pci_device_id"),
    )
    if pci_id:
        return pci_id
    plat = platform_stable_id(
        sighting.get("platform_path") or sighting.get("path"))
    if plat:
        return plat
    # Last resort: adapter-local id, still not a marketing name.
    adapter = sighting.get("adapter") or sighting.get("source") or "unknown"
    local = sighting.get("adapter_id") or sighting.get("id")
    if local:
        return f"adapter:{adapter}:{local}"
    return None


def merge_key(sighting):
    """Duplicates of one chip share PCI (preferred) or platform path."""
    sighting = sighting or {}
    kind = (sighting.get("kind") or "").lower()
    if kind == "cpu" or sighting.get("cpu_package") is not None:
        return cpu_stable_id(sighting.get("cpu_package", 0), None)
    pci_n = normalize_pci(sighting.get("pci"))
    if pci_n:
        # Join on PCI address so ROCm, Vulkan, and sysfs sightings of the
        # same card merge even when one source omitted vendor/device IDs.
        # The stable_id still carries vendor/device IDs when they are known.
        return f"pci:{pci_n}"
    plat = sighting.get("platform_path") or sighting.get("path")
    if plat:
        return f"platform:{plat}"
    return stable_id_for(sighting)
