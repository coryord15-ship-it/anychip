"""AI-box catalog: adapters, inventory class, and live-command groups."""
from __future__ import annotations

from ai_boxes.families import BACKENDS, BOX_TITLES, BOXES, CLUSTER_LINKS, NPU_FOR_BOX

BOXES_META = {
    "strix-halo": {
        "sku_id": "strix-halo",
        "title": BOX_TITLES["strix-halo"],
        "vendor": "amd",
        "arch": "gfx1151",
        "adapters": ("rocm", "vulkan"),
        "class": "soc-unified",
        "npu": NPU_FOR_BOX["strix-halo"],
        "backends": BACKENDS["strix-halo"],
        "cluster_links": CLUSTER_LINKS["strix-halo"],
        "in_house": False,
        "note": (
            "Cory's Strix Halo becomes the first in-house box once bought. "
            "Until then every live row stays UNVERIFIED."
        ),
        "inventory_fixture": "tests/fixtures/inventory/strix-halo.json",
        "spec": "specs/strix-halo.json",
    },
    "dgx-spark": {
        "sku_id": "dgx-spark",
        "title": BOX_TITLES["dgx-spark"],
        "vendor": "nvidia",
        "arch": "gb10",
        "adapters": ("cuda",),
        "class": "soc-unified",
        "npu": NPU_FOR_BOX["dgx-spark"],
        "backends": BACKENDS["dgx-spark"],
        "cluster_links": CLUSTER_LINKS["dgx-spark"],
        "in_house": False,
        "note": "Live CUDA runs are the owner step. Rows stay UNVERIFIED.",
        "inventory_fixture": "tests/fixtures/inventory/dgx-spark.json",
        "spec": "specs/dgx-spark.json",
    },
    "apple-m4-max": {
        "sku_id": "apple-m4-max",
        "title": BOX_TITLES["apple-m4-max"],
        "vendor": "apple",
        "arch": "apple-silicon",
        "adapters": ("metal", "apple_ane"),
        "class": "soc-unified",
        "npu": NPU_FOR_BOX["apple-m4-max"],
        "backends": BACKENDS["apple-m4-max"],
        "cluster_links": CLUSTER_LINKS["apple-m4-max"],
        "in_house": False,
        "note": "Live macOS runs are the owner step. Rows stay UNVERIFIED.",
        "inventory_fixture": "tests/fixtures/inventory/apple-silicon.json",
        "spec": "specs/apple-m4-max.json",
    },
}


def box_meta(box):
    if box not in BOXES_META:
        raise KeyError(f"unknown AI box {box!r}")
    return dict(BOXES_META[box])


def all_boxes():
    return [box_meta(name) | {"id": name} for name in BOXES]
