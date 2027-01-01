#!/usr/bin/env python3
"""Render the public chip matrix from accepted submission bundles.

One row per chip (CPU / GPU / SoC / NPU, any vendor, including Apple
Metal with no baseline yet). One column per feature/format. Each cell
is NATIVE (measured number + link to signed record), EMULATED (link to
emulation code / fix pack), or WALL.

Fixture submissions are labelled FIXTURE DATA and are not real
measurements.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CELL_STATUSES = ("NATIVE", "EMULATED", "WALL")


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def iter_bundles(paths):
    for raw in paths:
        path = Path(raw)
        if path.is_dir():
            for child in sorted(path.glob("*.json")):
                yield child, load_json(child)
        elif path.suffix.lower() == ".json":
            yield path, load_json(path)


def cell_from_record(rec, source_path):
    status = rec.get("status")
    link = rec.get("evidence") or str(source_path)
    if status == "NATIVE":
        measured = rec.get("measured")
        unit = rec.get("unit") or ""
        text = f"NATIVE {measured} {unit}".strip()
        return {
            "status": "NATIVE",
            "measured": measured,
            "unit": rec.get("unit"),
            "text": text,
            "link": link,
            "bundle_id": rec.get("id"),
        }
    if status == "EMULATED":
        emu = rec.get("emulation") or {}
        emu_link = emu.get("path") or emu.get("fixpack") or link
        measured = rec.get("measured")
        text = "EMULATED"
        if measured is not None:
            unit = rec.get("unit") or ""
            text = f"EMULATED {measured} {unit}".strip()
        return {
            "status": "EMULATED",
            "measured": measured,
            "unit": rec.get("unit"),
            "text": text,
            "link": emu_link,
            "bundle_id": rec.get("id"),
        }
    reason = rec.get("wall_reason") or "wall"
    return {
        "status": "WALL",
        "measured": None,
        "unit": None,
        "text": "WALL",
        "link": link,
        "note": reason,
        "bundle_id": rec.get("id"),
    }


def build_cells(index, bundles):
    chips = index["chips"]
    features = index["features"]
    matrix = {chip["id"]: {feat: None for feat in features} for chip in chips}
    sources = []
    fixture = False
    for path, bundle in bundles:
        if bundle.get("fixture") or "FIXTURE DATA" in str(bundle.get("label") or ""):
            fixture = True
        sources.append({
            "path": str(path),
            "bundle_id": bundle.get("bundle_id"),
            "result_hash": bundle.get("result_hash"),
            "environment_hash": bundle.get("environment_hash"),
            "fixture": bool(bundle.get("fixture")),
        })
        sku = bundle.get("sku_id")
        for rec in bundle.get("records") or []:
            chip_id = rec.get("sku_id") or sku
            feature = rec.get("feature")
            if chip_id not in matrix or feature not in matrix[chip_id]:
                continue
            matrix[chip_id][feature] = cell_from_record(rec, path)
    return matrix, sources, fixture


def render_markdown(index, matrix, sources, fixture):
    lines = [
        "# AnyChip public chip matrix",
        "",
    ]
    if fixture:
        lines.append("**FIXTURE DATA — not a real measurement.**")
        lines.append("")
    lines.append(
        "One row per chip. One column per feature/format. "
        "NATIVE cells carry the measured number and a link to the signed "
        "record. EMULATED cells link to the emulation code or fix pack. "
        "WALL cells record a documented wall. Empty cells are unmeasured."
    )
    lines.append("")
    header = "| Chip | Kind | Vendor | " + " | ".join(index["features"]) + " |"
    sep = "|---|---|---|" + "|".join(["---"] * len(index["features"])) + "|"
    lines.append(header)
    lines.append(sep)
    by_id = {c["id"]: c for c in index["chips"]}
    for chip in index["chips"]:
        cells = []
        for feat in index["features"]:
            cell = matrix[chip["id"]].get(feat)
            if not cell:
                if chip.get("baseline") is None:
                    cells.append("no baseline yet")
                else:
                    cells.append("—")
                continue
            link = cell.get("link") or ""
            cells.append(f"{cell['text']} ([record]({link}))")
        lines.append(
            f"| {chip['name']} | {chip['kind']} | {chip['vendor']} | "
            + " | ".join(cells) + " |"
        )
    lines.append("")
    lines.append("## Accepted signed records")
    lines.append("")
    if not sources:
        lines.append("No accepted submissions yet.")
    for src in sources:
        label = " FIXTURE DATA" if src.get("fixture") else ""
        lines.append(
            f"- `{src.get('bundle_id')}` result `{src.get('result_hash')}` "
            f"from `{src.get('path')}`{label}"
        )
    lines.append("")
    _ = by_id
    return "\n".join(lines)


def render_html(index, matrix, sources, fixture):
    def esc(value):
        return html.escape("" if value is None else str(value))

    parts = [
        "<!DOCTYPE html>",
        "<html lang='en'><head><meta charset='utf-8'>",
        "<title>AnyChip public chip matrix</title>",
        "<style>",
        "body{font-family:sans-serif;margin:1.5rem;}",
        "table{border-collapse:collapse;}",
        "th,td{border:1px solid #ccc;padding:0.35rem 0.5rem;}",
        ".NATIVE{background:#e5f6e5;}",
        ".EMULATED{background:#fff4d6;}",
        ".WALL{background:#f6e5e5;}",
        ".empty{color:#666;}",
        "</style></head><body>",
        "<h1>AnyChip public chip matrix</h1>",
    ]
    if fixture:
        parts.append("<p><strong>FIXTURE DATA — not a real measurement.</strong></p>")
    parts.append(
        "<p>NATIVE: measured number + signed record. "
        "EMULATED: emulation code / fix pack. WALL: documented wall.</p>"
    )
    parts.append("<table><thead><tr><th>Chip</th><th>Kind</th><th>Vendor</th>")
    for feat in index["features"]:
        parts.append(f"<th>{esc(feat)}</th>")
    parts.append("</tr></thead><tbody>")
    for chip in index["chips"]:
        parts.append(
            "<tr>"
            f"<td>{esc(chip['name'])}</td>"
            f"<td>{esc(chip['kind'])}</td>"
            f"<td>{esc(chip['vendor'])}</td>"
        )
        for feat in index["features"]:
            cell = matrix[chip["id"]].get(feat)
            if not cell:
                empty = "no baseline yet" if chip.get("baseline") is None else "—"
                parts.append(f"<td class='empty'>{esc(empty)}</td>")
                continue
            klass = cell["status"]
            link = esc(cell.get("link") or "")
            parts.append(
                f"<td class='{klass}'>{esc(cell['text'])} "
                f"<a href='{link}'>record</a></td>"
            )
        parts.append("</tr>")
    parts.append("</tbody></table>")
    parts.append("<h2>Accepted signed records</h2><ul>")
    for src in sources:
        extra = " FIXTURE DATA" if src.get("fixture") else ""
        parts.append(
            f"<li><code>{esc(src.get('bundle_id'))}</code> "
            f"{esc(src.get('result_hash'))}{esc(extra)}</li>"
        )
    parts.append("</ul></body></html>")
    return "\n".join(parts) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the AnyChip chip matrix")
    ap.add_argument("--index", default=str(ROOT / "chips" / "index.json"))
    ap.add_argument("--submissions", nargs="*", default=None,
                    help="bundle files or directories")
    ap.add_argument("--out", default=str(ROOT / "docs"))
    ap.add_argument("--include-fixtures", action="store_true",
                    help="also read submissions/fixtures (labelled FIXTURE DATA)")
    args = ap.parse_args(argv)
    index = load_json(args.index)
    paths = list(args.submissions or [])
    if not paths:
        paths.append(str(ROOT / "accepted"))
        if args.include_fixtures:
            paths.append(str(ROOT / "submissions" / "fixtures"))
    bundles = list(iter_bundles(paths))
    matrix, sources, fixture = build_cells(index, bundles)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    md = render_markdown(index, matrix, sources, fixture)
    html_text = render_html(index, matrix, sources, fixture)
    (out / "MATRIX.md").write_text(md, encoding="utf-8")
    (out / "index.html").write_text(html_text, encoding="utf-8")
    summary = {
        "chips": len(index["chips"]),
        "features": len(index["features"]),
        "bundles": len(sources),
        "fixture": fixture,
        "out": str(out),
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
