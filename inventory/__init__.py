"""System inventory: every compute chip, merged across adapters.

Phase 10 device attribution (hwmon <-> PCI <-> HIP index <-> DRM card)
is reused from trust.attribution. This package does not reimplement
that cross-check.

BLOCKED is not a status. Unavailable devices are recorded as walls:
available / driver-missing / disabled / passthrough / unsupported.
"""
from inventory.classify import CLASSES, STATUSES, classify_device
from inventory.collect import (
    collect_inventory,
    diff_inventories,
    load_inventory_fixture,
)
from inventory.select import resolve_selection

__all__ = [
    "CLASSES",
    "STATUSES",
    "classify_device",
    "collect_inventory",
    "diff_inventories",
    "load_inventory_fixture",
    "resolve_selection",
]
