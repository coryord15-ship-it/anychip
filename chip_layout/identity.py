"""Derive chip-id, vendor, and unit-id from inventory identity facts."""
from __future__ import annotations

from chip_layout.paths import sanitize_chip_id, sanitize_unit_id, sanitize_vendor
from inventory.ids import stable_id_for


def _hex(value):
    if value is None or value == "":
        return None
    text = str(value).strip().lower()
    if text.startswith("0x"):
        text = text[2:]
    if text.startswith("fixture:"):
        return None
    return text or None


def chip_id_for(device):
    """Hardware ID for the chip folder. Never a marketing name."""
    device = device or {}
    arch = str(device.get("arch") or "").strip().lower()
    if arch.startswith("gfx") and arch not in ("gfx",):
        return sanitize_chip_id(arch), "gfx_target", arch
    sm = device.get("sm") or device.get("cuda_sm") or device.get("compute_capability")
    if sm:
        text = str(sm).strip().lower().replace(".", "")
        if not text.startswith("sm"):
            text = f"sm_{text}"
        return sanitize_chip_id(text), "cuda_sm", str(sm)
    apple = (
        device.get("apple_hw_family")
        or device.get("hw_family")
        or device.get("apple_family")
    )
    if apple:
        return sanitize_chip_id(str(apple)), "apple_hw_family", str(apple)
    kind = (device.get("class") or device.get("kind") or "").lower()
    if kind == "cpu" or device.get("cpu_package") is not None:
        package = device.get("cpu_package", 0)
        return sanitize_chip_id(f"cpu-package-{package}"), "inventory_cpu", (
            f"cpu:package:{package}")
    vid = _hex(device.get("vendor_id"))
    did = _hex(device.get("device_id") or device.get("pci_device_id"))
    if vid and did:
        return sanitize_chip_id(f"{vid}-{did}"), "pci_vendor_device", f"{vid}:{did}"
    pci_id = device.get("pci_id")
    if pci_id and ":" in str(pci_id):
        left, right = str(pci_id).lower().split(":", 1)
        if not right.startswith("fixture"):
            return sanitize_chip_id(f"{left}-{right}"), "pci_vendor_device", str(pci_id)
    stable = device.get("stable_id") or stable_id_for(device)
    if stable:
        return sanitize_chip_id(stable), "inventory_stable_id", stable
    return "unknown", "unknown", None


def vendor_for(device):
    device = device or {}
    vendor = device.get("vendor")
    if vendor:
        return sanitize_vendor(vendor)
    vid = _hex(device.get("vendor_id"))
    if vid == "1002":
        return "amd"
    if vid == "10de":
        return "nvidia"
    if vid == "8086":
        return "intel"
    if vid == "106b":
        return "apple"
    return "unknown"


def family_for(device):
    family = (device or {}).get("family")
    if not family or str(family).lower() in ("unknown family", "unknown"):
        return "unknown"
    return str(family)


def unit_id_for(device):
    device = device or {}
    stable = device.get("stable_id") or stable_id_for(device)
    if not stable:
        raise ValueError("inventory did not produce a stable unit id")
    return str(stable), sanitize_unit_id(stable)


def identity_facts(device):
    chip_id, chip_id_source, chip_id_raw = chip_id_for(device)
    unit_id, unit_folder = unit_id_for(device)
    return {
        "vendor": vendor_for(device),
        "chip_id": chip_id,
        "chip_id_source": chip_id_source,
        "chip_id_raw": chip_id_raw,
        "family": family_for(device),
        "unit_id": unit_id,
        "unit_folder": unit_folder,
        "arch": device.get("arch"),
        "pci": device.get("pci"),
        "vendor_id": device.get("vendor_id"),
        "device_id": device.get("device_id") or device.get("pci_device_id"),
        "name": device.get("name"),
        "class": device.get("class") or device.get("kind"),
        "stable_id": device.get("stable_id"),
        "provenance": {
            "inventory_stable_id": device.get("stable_id"),
            "arch_source": "inventory adapter / driver",
            "pci_source": "sysfs PCI" if device.get("pci") else None,
            "name_is_not_chip_id": True,
        },
    }
