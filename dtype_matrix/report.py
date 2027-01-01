"""Per-family report-card sections. UNVERIFIED until live runs."""
from __future__ import annotations

from dtype_matrix.applicability import applicability_map
from dtype_matrix.common import UNMEASURED_NOTE
from dtype_matrix.families import FAMILIES, FAMILY_TITLES
from dtype_matrix.isa import family_isa_decision
from dtype_matrix.scheduler import cell_counts, filter_report
from dtype_matrix.strix_halo import build_model

INTRO = (
    "Phase 13 dtype-matrix families. Each family crosses the dtype "
    "registry after the Phase 12 per-type applicability filter. "
    "Every row stays UNVERIFIED until a live run. Fixture harness "
    "output is not copied onto this card as a measurement."
)


def _arch_for_spec(spec):
    spec = spec or {}
    for key in ("arch", "gfx", "device", "sku_id", "id"):
        value = str(spec.get(key) or "").lower()
        if "1201" in value or "9070" in value:
            return "gfx1201"
        if "1010" in value or "5700" in value:
            return "gfx1010"
        if "1151" in value or "strix" in value:
            return "gfx1151"
    return spec.get("arch") or spec.get("gfx")


def family_section(family, *, arch=None, registry=None):
    appl = applicability_map(family, registry)
    rows = []
    walls = 0
    emulated = 0
    for fmt, mode in appl["applicability"].items():
        decision = family_isa_decision(arch, family, fmt) if arch else {}
        wall = bool(decision.get("isa_wall"))
        if wall:
            walls += 1
        if decision.get("run_path") == "emulated":
            emulated += 1
        rows.append({
            "format": fmt,
            "mode": mode,
            "note": appl["notes"].get(fmt),
            "run_path": decision.get("run_path"),
            "wall_reason": decision.get("wall_reason"),
            "fixpack": decision.get("fixpack"),
            "measured": None,
            "verdict": "UNVERIFIED",
            "verification": "UNVERIFIED",
        })
    section = {
        "family": family,
        "title": FAMILY_TITLES[family],
        "asked": appl["n_applicable"],
        "answered": 0,
        "wall": walls,
        "emulated": emulated,
        "skipped": appl["n_skipped"],
        "verdict": "UNVERIFIED",
        "verification": "UNVERIFIED",
        "rows": rows,
        "note": UNMEASURED_NOTE,
    }
    if family == "strix_halo_roofline":
        section["model"] = build_model()
        section["live_data"] = "UNVERIFIED"
        section["note"] = (
            "Strix Halo bandwidth-capped roofline model is built. "
            "Live data UNVERIFIED until the box exists."
        )
        model = section.get("model") or {}
        model.pop("label", None)
        model.pop("fixture", None)
    return section


def report_card_section(spec=None, *, registry=None):
    arch = _arch_for_spec(spec)
    families = [family_section(f, arch=arch, registry=registry) for f in FAMILIES]
    counts = cell_counts(registry=registry, arch=arch)
    return {
        "title": "Phase 13 dtype-matrix families",
        "intro": INTRO,
        "arch": arch,
        "families": families,
        "n_families": len(families),
        "n_cells": counts["n_cells"],
        "per_family": counts["per_family"],
        "answered": 0,
        "verdict": "UNVERIFIED",
        "verification": "UNVERIFIED",
        "filter": filter_report(registry=registry),
    }


def system_section(inventory=None, *, registry=None):
    devices = []
    for dev in (inventory or {}).get("devices") or []:
        arch = dev.get("arch")
        devices.append({
            "stable_id": dev.get("stable_id"),
            "class": dev.get("class"),
            "arch": arch,
            "section": report_card_section(
                {"arch": arch, "sku_id": dev.get("stable_id")},
                registry=registry),
        })
    return {
        "title": "Phase 13 dtype-matrix families",
        "intro": INTRO,
        "devices": devices,
        "n_devices": len(devices),
        "verdict": "UNVERIFIED",
        "verification": "UNVERIFIED",
        "filter": filter_report(registry=registry),
    }


def render_markdown(section):
    lines = [
        f"## {section.get('title') or 'Phase 13 dtype-matrix families'}",
        "",
        section.get("intro") or INTRO,
        "",
    ]
    if section.get("n_cells") is not None:
        lines.append(
            f"Scheduler cells after the applicability filter: "
            f"{section.get('n_cells')}. Answered: 0. Verdict: UNVERIFIED."
        )
        lines.append("")
    families = section.get("families")
    if families is None and section.get("devices"):
        for dev in section["devices"]:
            lines.append(
                f"### {dev.get('stable_id')} ({dev.get('class')}, "
                f"{dev.get('arch') or 'unknown'})"
            )
            lines.append("")
            inner = dev.get("section") or {}
            lines.extend(_render_families(inner.get("families") or []))
        lines.append("")
        return lines
    lines.extend(_render_families(families or []))
    lines.append("")
    return lines


def _render_families(families):
    lines = [
        "| Family | Asked types | Answered | Wall | Emulated | Verdict |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for fam in families:
        lines.append(
            f"| {fam.get('title') or fam.get('family')} | "
            f"{fam.get('asked')} | {fam.get('answered')} | "
            f"{fam.get('wall')} | {fam.get('emulated')} | "
            f"{fam.get('verdict')} |"
        )
        if fam.get("family") == "strix_halo_roofline":
            lines.append("")
            lines.append(
                "Strix Halo live data: UNVERIFIED until the box exists. "
                "The bandwidth-capped model is present; no live numbers "
                "are recorded."
            )
            lines.append("")
    lines.append("")
    return lines


def render_html(section):
    parts = [
        f"<h2>{section.get('title') or 'Phase 13 dtype-matrix families'}</h2>",
        f"<p>{section.get('intro') or INTRO}</p>",
        "<table><thead><tr><th>Family</th><th>Asked types</th>"
        "<th>Answered</th><th>Wall</th><th>Emulated</th>"
        "<th>Verdict</th></tr></thead><tbody>",
    ]
    families = section.get("families") or []
    if not families and section.get("devices"):
        for dev in section["devices"]:
            families.extend((dev.get("section") or {}).get("families") or [])
    for fam in families:
        parts.append(
            "<tr>"
            f"<td>{fam.get('title') or fam.get('family')}</td>"
            f"<td>{fam.get('asked')}</td>"
            f"<td>{fam.get('answered')}</td>"
            f"<td>{fam.get('wall')}</td>"
            f"<td>{fam.get('emulated')}</td>"
            f"<td>{fam.get('verdict')}</td>"
            "</tr>"
        )
    parts.append("</tbody></table>")
    parts.append("<p>Every row stays UNVERIFIED until a live run.</p>")
    return parts
