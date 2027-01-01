"""Register Phase 11 AI-box families with battery_scheduler."""
from __future__ import annotations

from ai_boxes.families import (
    BOXES,
    DEEP_FAMILIES,
    FAKE_FAMILY_BASE_S,
    FAMILIES,
    FAMILY_CELLS,
    FAMILY_TITLES,
)

PILOT_SIZE = 64
FULL_REPS = 3


def ai_box_cells(*, boxes=None, families=None):
    boxes = tuple(boxes) if boxes else BOXES
    families = tuple(families) if families else FAMILIES
    cells = []
    for box in boxes:
        for family in families:
            for fmt, size, layout in FAMILY_CELLS[family]:
                cells.append({
                    "id": f"aibox/{box}/{family}/{fmt}/{size}/{layout}",
                    "format": fmt,
                    "family": family,
                    "size": int(size),
                    "shape": f"{box}/{fmt}/{size}/{layout}",
                    "layout": layout,
                    "accumulator": "n/a",
                    "pilot_size": PILOT_SIZE,
                    "pilot_reps": 1,
                    "full_reps": FULL_REPS,
                    "depth": "deep" if family in DEEP_FAMILIES else "shallow",
                    "checkpoint": f"ckpt:aibox:{box}:{family}",
                    "kernel": f"kern:aibox:{family}:{fmt}",
                    "format_status": "ai_box",
                    "value_tags": ["ai_box", family, box],
                    "anomaly": False,
                    "title": FAMILY_TITLES[family],
                    "box": box,
                    "verification": "UNVERIFIED",
                    "axis": "ai_boxes",
                })
    return cells


def cell_counts():
    cells = ai_box_cells()
    per_family = {name: 0 for name in FAMILIES}
    per_box = {name: 0 for name in BOXES}
    for cell in cells:
        per_family[cell["family"]] += 1
        per_box[cell["box"]] += 1
    return {
        "n_families": len(FAMILIES),
        "n_boxes": len(BOXES),
        "n_cells": len(cells),
        "per_family": per_family,
        "per_box": per_box,
    }


def _scheduler_modules():
    import sys
    seen = []
    for name in ("battery_scheduler", "__main__"):
        mod = sys.modules.get(name)
        if mod is None or not hasattr(mod, "register_catalog"):
            continue
        if mod not in seen:
            seen.append(mod)
    if not seen:
        import battery_scheduler as bs
        seen.append(bs)
    return seen


def register_with_scheduler():
    for bs in _scheduler_modules():
        bs.register_catalog(
            "ai-boxes",
            ai_box_cells,
            family_base_s=FAKE_FAMILY_BASE_S,
        )
    return list(FAMILIES)
