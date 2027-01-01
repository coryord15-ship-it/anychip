"""Per-format question coverage for report cards.

asked / answered / wall. Missing live runs stay UNVERIFIED.
Fixture catalogs are labelled FIXTURE DATA and never copied as
measurements.
"""
from __future__ import annotations

from questions.catalog import load_catalog
from questions.expand import expand_all, expand_format
from questions.ledger import HOME_FORMATS, build_ledger
from questions.rules import device_accepts_format
from questions.scheduler import gemm_filter_report

import dtype_registry

COVERAGE_INTRO = (
    "Phase 12 question coverage per format: asked / answered / wall. "
    "Asked counts come from the expander. Answered stays 0 and every "
    "row stays UNVERIFIED until a live run. Walls are results. "
    "When the committed catalog is absent the expander uses fixture "
    "question text, never as a measurement."
)


def _empty_coverage(fmt, asked, *, source, label, walls=0):
    return {
        "format": fmt,
        "asked": asked,
        "answered": 0,
        "wall": walls,
        "verdict": "UNVERIFIED",
        "verification": "UNVERIFIED",
        "source": source,
        "label": label,
    }


def format_coverage(fmt, *, catalog=None, expansion=None):
    catalog = catalog or load_catalog()
    expansion = expansion or expand_format(fmt, catalog=catalog)
    walls = 0
    if expansion["format"] in HOME_FORMATS:
        ledger = build_ledger(expansion["format"], catalog=catalog,
                              expansion=expansion)
        walls = ledger["n_wall"]
    return _empty_coverage(
        expansion["format"], expansion["n"],
        source=catalog["source"], label=catalog.get("label"), walls=walls)


def coverage_table(*, catalog=None, device=None, formats=None):
    catalog = catalog or load_catalog()
    registry = dtype_registry.load_registry()
    names = list(formats) if formats else [e["name"] for e in registry["types"]]
    if device is not None:
        by_name = {e["name"]: e for e in registry["types"]}
        names = [n for n in names if device_accepts_format(device, by_name.get(n))]
    expansion = expand_all(catalog=catalog, registry=registry, formats=names,
                           device=device)
    rows = []
    asked_total = 0
    wall_total = 0
    for name in names:
        payload = expansion["sets"].get(name) or expand_format(
            name, catalog=catalog, device=device)
        cov = format_coverage(name, catalog=catalog, expansion=payload)
        rows.append(cov)
        asked_total += cov["asked"]
        wall_total += cov["wall"]
    filt = gemm_filter_report(registry)
    return {
        "title": "Question coverage",
        "intro": COVERAGE_INTRO,
        "source": catalog["source"],
        "label": catalog.get("label"),
        "fixture": catalog.get("fixture"),
        "rows": rows,
        "asked": asked_total,
        "answered": 0,
        "wall": wall_total,
        "verdict": "UNVERIFIED",
        "n_formats": len(rows),
        "gemm_filter": filt,
        "counting_basis": None,
        "note": (
            "No live Phase 12 question run is recorded. "
            "Answered is 0; every row is UNVERIFIED."
        ),
    }


def report_card_section(spec=None, *, device=None):
    section = coverage_table(device=device)
    sku = None
    arch = None
    sku_id = None
    if isinstance(spec, dict):
        sku = spec.get("sku") or spec.get("sku_id")
        sku_id = spec.get("sku_id")
        arch = spec.get("arch")
    if device is None and (sku_id or arch):
        klass = "cpu" if sku_id == "ryzen-9-9900x3d" else "dgpu"
        device = {"class": klass, "status": "available"}
        section = coverage_table(device=device)
    section["sku"] = sku
    section["arch"] = arch
    section["title"] = "Question coverage"
    section["intro"] = COVERAGE_INTRO
    return section


def system_coverage(inventory=None):
    devices = (inventory or {}).get("devices") or []
    per_device = []
    asked = 0
    walls = 0
    catalog = load_catalog()
    for dev in devices:
        table = coverage_table(catalog=catalog, device=dev)
        per_device.append({
            "stable_id": dev.get("stable_id"),
            "class": dev.get("class"),
            "asked": table["asked"],
            "answered": 0,
            "wall": table["wall"],
            "verdict": "UNVERIFIED",
            "n_formats": table["n_formats"],
        })
        asked += table["asked"]
        walls += table["wall"]
    if not devices:
        table = coverage_table(catalog=catalog)
        asked = table["asked"]
        walls = table["wall"]
        per_device = []
    return {
        "title": "Question coverage",
        "intro": COVERAGE_INTRO,
        "source": catalog["source"],
        "label": catalog.get("label"),
        "asked": asked,
        "answered": 0,
        "wall": walls,
        "verdict": "UNVERIFIED",
        "devices": per_device,
        "fixture": bool((inventory or {}).get("fixture") or catalog.get("fixture")),
    }


def render_coverage_markdown(section):
    lines = [
        f"## {section.get('title') or 'Question coverage'}",
        "",
        section.get("intro") or COVERAGE_INTRO,
        "",
    ]
    if section.get("fixture") or section.get("label"):
        lines.append(
            "Catalog source: fixture question text "
            "(committed catalog files are absent). Not a measurement."
        )
        lines.append("")
    lines.append(
        f"Asked {section.get('asked', 0)} / answered {section.get('answered', 0)} / "
        f"wall {section.get('wall', 0)}. Verdict: {section.get('verdict') or 'UNVERIFIED'}."
    )
    lines.append("")
    if section.get("devices"):
        lines.append("| Chip | Class | Formats | Asked | Answered | Wall | Verdict |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |")
        for row in section["devices"]:
            lines.append(
                f"| {row.get('stable_id')} | {row.get('class')} | "
                f"{row.get('n_formats')} | {row.get('asked')} | "
                f"{row.get('answered')} | {row.get('wall')} | "
                f"{row.get('verdict')} |")
        lines.append("")
    rows = section.get("rows") or []
    if rows:
        lines.append("| Format | Asked | Answered | Wall | Verdict |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in rows:
            lines.append(
                f"| {row['format']} | {row['asked']} | {row['answered']} | "
                f"{row['wall']} | {row['verdict']} |")
        lines.append("")
    filt = section.get("gemm_filter") or {}
    if filt:
        lines.append(
            f"GEMM applicability filter removed {filt.get('cells_removed')} "
            f"cells ({filt.get('n_nongemm_types')} non-GEMM types)."
        )
        lines.append("")
    lines.append("Walls are results.")
    lines.append("")
    return lines
