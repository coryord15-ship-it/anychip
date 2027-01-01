"""AI-box report cards. Every measured row stays UNVERIFIED until live."""
from __future__ import annotations

from pathlib import Path

from ai_boxes.boxes import BOXES, box_meta
from ai_boxes.common import (
    FIXTURE_LABEL,
    KERNEL_KIND,
    UNMEASURED_NOTE,
    WORKLOAD_KIND,
    read_json,
    repo_root,
)
from ai_boxes.families import FAMILIES, FAMILY_TITLES
from ai_boxes.harness import run_harness

INTRO = (
    "Phase 11 AI-box report card. Claimed vendor specs are listed with "
    "sources. Measured rows stay UNVERIFIED until a live run. Fixture "
    "harness output is FIXTURE DATA and is not copied onto this card as "
    "a measurement. Kernel-bench TF/TOPS stay in a separate table from "
    "real-generation tok/s. Unavailable paths are recorded as walls."
)


def _spec_for(box, root=None):
    root = Path(root) if root else repo_root()
    meta = box_meta(box)
    path = root / meta["spec"]
    return read_json(path)


def family_section(family, *, box, fixture=True):
    rec = run_harness(family, box=box, fixture=fixture)
    rows = [{
        "id": f"{family}.status",
        "label": FAMILY_TITLES[family],
        "claimed": None,
        "measured": None,
        "kernel_measured": None,
        "workload_measured": None,
        "kernel_kind": KERNEL_KIND,
        "workload_kind": WORKLOAD_KIND,
        "verdict": "UNVERIFIED",
        "verification": "UNVERIFIED",
        "note": UNMEASURED_NOTE,
    }]
    if family == "prefill_vs_decode":
        rows = [
            {
                "id": "prefill_tok_s",
                "label": "Prefill tok/s",
                "measured": None,
                "unit": "tok/s",
                "kind": WORKLOAD_KIND,
                "verdict": "UNVERIFIED",
            },
            {
                "id": "decode_tok_s",
                "label": "Decode tok/s",
                "measured": None,
                "unit": "tok/s",
                "kind": WORKLOAD_KIND,
                "verdict": "UNVERIFIED",
            },
        ]
    if family == "bandwidth_roofline":
        rows = [
            {
                "id": "claimed_bandwidth_gbs",
                "label": "Claimed memory bandwidth",
                "measured": None,
                "unit": "GB/s",
                "kind": "claim",
                "verdict": "UNVERIFIED",
            },
            {
                "id": "measured_bandwidth_gbs",
                "label": "Measured memory bandwidth",
                "measured": None,
                "unit": "GB/s",
                "kind": WORKLOAD_KIND,
                "verdict": "UNVERIFIED",
            },
            {
                "id": "decode_pct_bandwidth_bound",
                "label": "Decode speed as % of bandwidth bound",
                "measured": None,
                "unit": "%",
                "kind": WORKLOAD_KIND,
                "verdict": "UNVERIFIED",
            },
            {
                "id": "kernel_peak_tops",
                "label": "Kernel-bench peak (kernel column only)",
                "measured": None,
                "unit": "TOPS",
                "kind": KERNEL_KIND,
                "verdict": "UNVERIFIED",
            },
        ]
    return {
        "family": family,
        "title": FAMILY_TITLES[family],
        "box": box,
        "answered": 0,
        "verdict": "UNVERIFIED",
        "verification": "UNVERIFIED",
        "rows": rows,
        "harness_status": rec.get("status"),
        "wall_reason": rec.get("wall_reason"),
        "note": UNMEASURED_NOTE,
        "fixture_label": FIXTURE_LABEL,
    }


def claimed_rows(spec):
    rows = []
    for name, field in (spec.get("fields") or {}).items():
        value = field.get("value")
        rows.append({
            "id": name,
            "label": name.replace("_", " "),
            "claimed": value,
            "unit": field.get("unit"),
            "sources": field.get("sources") or [],
            "note": field.get("note"),
            "measured": None,
            "verdict": "UNVERIFIED",
            "verification": "UNVERIFIED",
            "unsourced": value is None,
        })
    return rows


def report_card(box, *, root=None, fixture=True):
    spec = _spec_for(box, root=root)
    families = [family_section(f, box=box, fixture=fixture) for f in FAMILIES]
    return {
        "title": f"AI-box report card: {spec.get('sku') or box}",
        "intro": INTRO,
        "box": box,
        "sku_id": spec.get("sku_id"),
        "sku": spec.get("sku"),
        "class": "soc-unified",
        "claimed": claimed_rows(spec),
        "families": families,
        "n_families": len(families),
        "answered": 0,
        "verdict": "UNVERIFIED",
        "verification": "UNVERIFIED",
        "kernel_vs_workload": (
            "Kernel-bench TF/TOPS and real-generation tok/s never share "
            "a column or a comparison."
        ),
        "fixture": bool(fixture),
        "label": FIXTURE_LABEL if fixture else None,
        "counting_basis_id": "tops_v1",
    }


def all_report_cards(*, root=None, fixture=True):
    return [report_card(box, root=root, fixture=fixture) for box in BOXES]


def _box_from_spec(spec=None, box=None):
    spec = spec or {}
    sku = spec.get("sku_id") or box
    if sku in BOXES:
        return sku
    arch = str(spec.get("arch") or "").lower()
    vendor = str(spec.get("vendor") or "").lower()
    if arch == "gfx1151" or sku in ("gfx1151", "strix-halo"):
        return "strix-halo"
    if vendor == "nvidia" or "gb10" in arch or arch.startswith("sm_"):
        return "dgx-spark"
    if vendor == "apple" or "apple" in arch or arch in ("apple9", "metal"):
        return "apple-m4-max"
    if spec.get("class") == "soc-unified" and vendor == "amd":
        return "strix-halo"
    return None


def report_card_section(spec=None, *, box=None):
    resolved = _box_from_spec(spec, box=box)
    if resolved:
        return report_card(resolved, fixture=True)
    return {
        "title": "Phase 11 AI-box families",
        "intro": INTRO,
        "applies": False,
        "note": "AI-box battery applies to unified-memory AI boxes.",
        "verdict": "UNVERIFIED",
        "families": [],
    }


def system_section(inventory=None):
    devices = []
    for dev in (inventory or {}).get("devices") or []:
        if dev.get("class") != "soc-unified":
            continue
        box = None
        arch = str(dev.get("arch") or "").lower()
        vendor = str(dev.get("vendor") or "").lower()
        if arch == "gfx1151" or vendor == "amd":
            box = "strix-halo"
        elif vendor == "nvidia" or "gb10" in arch or arch.startswith("sm_"):
            box = "dgx-spark"
        elif vendor == "apple" or "apple" in arch or arch.startswith("metal"):
            box = "apple-m4-max"
        devices.append({
            "stable_id": dev.get("stable_id"),
            "class": dev.get("class"),
            "arch": dev.get("arch"),
            "box": box,
            "section": report_card(box, fixture=True) if box else None,
        })
    return {
        "title": "Phase 11 AI-box families",
        "intro": INTRO,
        "devices": devices,
        "n_devices": len(devices),
        "verdict": "UNVERIFIED",
        "verification": "UNVERIFIED",
        "fixture": bool((inventory or {}).get("fixture")),
        "label": FIXTURE_LABEL if (inventory or {}).get("fixture") else None,
    }


def render_markdown(card):
    lines = [
        f"# {card.get('title') or 'AI-box report card'}",
        "",
        card.get("intro") or INTRO,
        "",
    ]
    if card.get("fixture") or card.get("label"):
        lines.append(card.get("label") or FIXTURE_LABEL)
        lines.append("")
    lines.append(f"Verdict: **{card.get('verdict') or 'UNVERIFIED'}**")
    lines.append("")
    lines.append(card.get("kernel_vs_workload") or "")
    lines.append("")
    if card.get("claimed"):
        lines.append("## Claimed vendor specs")
        lines.append("")
        lines.append("| Field | Claimed | Measured | Verdict |")
        lines.append("| --- | --- | --- | --- |")
        for row in card["claimed"]:
            claimed = row.get("claimed")
            if claimed is None:
                claimed_s = "UNVERIFIED"
            else:
                unit = row.get("unit") or ""
                claimed_s = f"{claimed} {unit}".strip()
            lines.append(
                f"| {row.get('label')} | {claimed_s} | — | UNVERIFIED |"
            )
        lines.append("")
    families = card.get("families")
    if families is None and card.get("devices"):
        for dev in card["devices"]:
            lines.append(
                f"## {dev.get('stable_id')} ({dev.get('class')})"
            )
            lines.append("")
            inner = dev.get("section") or {}
            lines.extend(_family_table(inner.get("families") or []))
        return lines
    lines.append("## Battery families")
    lines.append("")
    lines.extend(_family_table(families or []))
    lines.append("Every row stays UNVERIFIED until a live run.")
    lines.append("")
    return lines


def _family_table(families):
    lines = [
        "| Family | Answered | Kernel column | Workload column | Verdict |",
        "| --- | ---: | --- | --- | --- |",
    ]
    for fam in families:
        lines.append(
            f"| {fam.get('title') or fam.get('family')} | "
            f"{fam.get('answered', 0)} | {KERNEL_KIND} | {WORKLOAD_KIND} | "
            f"{fam.get('verdict')} |"
        )
        if fam.get("wall_reason"):
            lines.append("")
            lines.append(f"Wall: {fam['wall_reason']}")
            lines.append("")
    lines.append("")
    return lines


def render_html(card):
    parts = [
        f"<h1>{card.get('title') or 'AI-box report card'}</h1>",
        f"<p>{card.get('intro') or INTRO}</p>",
        f"<p>Verdict: {card.get('verdict') or 'UNVERIFIED'}</p>",
    ]
    if card.get("label"):
        parts.append(f"<p>{card['label']}</p>")
    parts.append("<table><thead><tr><th>Family</th><th>Verdict</th>"
                 "</tr></thead><tbody>")
    for fam in card.get("families") or []:
        parts.append(
            f"<tr><td>{fam.get('title')}</td>"
            f"<td>{fam.get('verdict')}</td></tr>"
        )
    parts.append("</tbody></table>")
    parts.append("<p>Every row stays UNVERIFIED until a live run.</p>")
    return parts
