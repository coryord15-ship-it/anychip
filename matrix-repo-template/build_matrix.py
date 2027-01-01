#!/usr/bin/env python3
"""Render the public chip matrix from accepted JSON submissions.

Each cell is NATIVE (measured number + link to the signed record),
EMULATED (link to emulation code / fix pack), or WALL.

Rig-measured microbench numbers are labelled 'rig-measured' and are
never presented as the chip ceiling. Kernel microbench columns are
never mixed with workload columns.

Fixture submissions are labelled FIXTURE DATA.
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from pathlib import Path

from verify_bundle import verify_bundle

ROOT = Path(__file__).resolve().parent
FIXTURE_LABEL = "FIXTURE DATA - not a real measurement"
RIG_LABEL = "rig-measured"
CELL_STATUSES = ("NATIVE", "EMULATED", "WALL")


def load_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def iter_bundles(directory):
    directory = Path(directory)
    if not directory.is_dir():
        return
    for path in sorted(directory.glob("*.json")):
        yield path, load_json(path)


def cell_from_record(record, source_name):
    status = str(record.get("cell_status") or record.get("status") or "").upper()
    if status not in CELL_STATUSES:
        if record.get("emulation"):
            status = "EMULATED"
        elif record.get("wall") or record.get("measured") is None:
            status = "WALL"
        else:
            status = "NATIVE"
    kind = record.get("kind")
    measured = record.get("measured")
    unit = record.get("unit") or ""
    label_bits = []
    if kind == "kernel_microbench" and measured is not None:
        label_bits.append(RIG_LABEL)
        label_bits.append("not a chip ceiling")
    if record.get("fixture") or (
            record.get("label") and "FIXTURE DATA" in str(record.get("label"))):
        label_bits.append("FIXTURE DATA")
    link = record.get("record_url") or record.get("evidence") or source_name
    if status == "EMULATED":
        link = record.get("emulation_url") or record.get("fixpack") or link
    return {
        "status": status,
        "measured": measured,
        "unit": unit,
        "kind": kind,
        "link": link,
        "label": "; ".join(label_bits) if label_bits else None,
        "column": record.get("column") or record.get("id"),
        "sku_id": record.get("sku_id"),
    }


def collect_cells(bundles):
    cells = {}
    for path, bundle in bundles:
        verdict = verify_bundle(bundle, require_signature=True)
        if not verdict["ok"]:
            raise ValueError(
                f"{path}: " + "; ".join(verdict["problems"]))
        sku = bundle.get("sku_id")
        source = path.name
        for record in bundle.get("records") or []:
            rec = dict(record)
            rec.setdefault("sku_id", sku)
            if bundle.get("fixture"):
                rec["fixture"] = True
                rec.setdefault("label", FIXTURE_LABEL)
            cell = cell_from_record(rec, source)
            column = cell.get("column")
            sku_id = cell.get("sku_id")
            if not column or not sku_id:
                continue
            if rec.get("measured") is not None:
                from counting import validate_throughput_record
                problems = validate_throughput_record(
                    rec, path=f"{path}:{column}")
                if problems:
                    raise ValueError("; ".join(problems))
                cell["counting_basis"] = rec.get("counting_basis")
                cell["sclk_stamp"] = rec.get("sclk_stamp")
            cells[(sku_id, column)] = cell
        for extra in bundle.get("matrix_cells") or []:
            rec = dict(extra)
            rec.setdefault("sku_id", sku)
            if bundle.get("fixture"):
                rec["fixture"] = True
            cell = cell_from_record(rec, source)
            cells[(cell["sku_id"], cell["column"])] = cell
    return cells


def default_cell(chip, column):
    return {
        "status": "WALL",
        "measured": None,
        "unit": column.get("unit"),
        "kind": column.get("kind"),
        "link": None,
        "label": chip.get("note"),
        "column": column["id"],
        "sku_id": chip["sku_id"],
    }


def format_cell(cell, html_mode=False):
    status = cell["status"]
    bits = [status]
    if status == "NATIVE" and cell.get("measured") is not None:
        unit = cell.get("unit") or ""
        bits.append(f"{cell['measured']} {unit}".strip())
    if cell.get("label"):
        bits.append(cell["label"])
    text = " — ".join(bits)
    link = cell.get("link")
    if html_mode:
        body = html.escape(text)
        if link:
            body += f' <a href="{html.escape(str(link))}">{html.escape(str(link))}</a>'
        return body
    if link:
        return f"{text} ([record]({link}))"
    return text


def render_markdown(catalog, cells, *, fixture_mode=False):
    lines = [
        "# AnyChip public chip matrix",
        "",
    ]
    if fixture_mode:
        lines.extend([
            f"**{FIXTURE_LABEL}.** Starter matrix built from fixture "
            "submissions. These numbers are not measurements.",
            "",
        ])
    lines.extend([
        "One row per chip (CPU / GPU / SoC / NPU, any vendor). "
        "Each cell is **NATIVE** (measured number + link to the signed "
        "record), **EMULATED** (link to emulation code / fix pack), or "
        "**WALL**.",
        "",
        "Rig-measured microbench numbers are labelled `rig-measured` and "
        "are never presented as the chip ceiling. Kernel microbench "
        "columns are never mixed with workload columns.",
        "",
    ])
    header = ["Chip", "Kind", "Vendor"] + [c["label"] for c in catalog["columns"]]
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "|".join(["---"] * len(header)) + "|")
    for chip in catalog["chips"]:
        row = [chip["name"], chip["kind"], chip["vendor"]]
        for column in catalog["columns"]:
            cell = cells.get((chip["sku_id"], column["id"])) or default_cell(
                chip, column)
            # Guard: never render a kernel number in a workload column.
            if (column.get("kind") == "workload"
                    and cell.get("kind") == "kernel_microbench"):
                cell = default_cell(chip, column)
                cell["label"] = "kind mismatch refused"
            row.append(format_cell(cell))
        lines.append("| " + " | ".join(row) + " |")
    lines.append("")
    return "\n".join(lines)


def render_html(catalog, cells, *, fixture_mode=False):
    parts = [
        "<!DOCTYPE html>",
        "<html lang='en'><head><meta charset='utf-8'>",
        "<title>AnyChip public chip matrix</title>",
        "<style>body{font-family:sans-serif;margin:2rem;}"
        "table{border-collapse:collapse;}td,th{border:1px solid #ccc;"
        "padding:0.4rem 0.6rem;vertical-align:top;}"
        ".WALL{color:#666;} .NATIVE{color:#064;} .EMULATED{color:#840;}"
        "</style></head><body>",
        "<h1>AnyChip public chip matrix</h1>",
    ]
    if fixture_mode:
        parts.append(
            f"<p><strong>{html.escape(FIXTURE_LABEL)}.</strong> "
            "Starter matrix built from fixture submissions. "
            "These numbers are not measurements.</p>")
    parts.append(
        "<p>Each cell is NATIVE (measured number + link to the signed "
        "record), EMULATED (link to emulation code / fix pack), or WALL. "
        "Rig-measured microbench numbers are labelled rig-measured and "
        "are never presented as the chip ceiling. Kernel microbench "
        "columns are never mixed with workload columns.</p>")
    parts.append("<table><thead><tr>")
    for heading in ["Chip", "Kind", "Vendor"] + [
            c["label"] for c in catalog["columns"]]:
        parts.append(f"<th>{html.escape(heading)}</th>")
    parts.append("</tr></thead><tbody>")
    for chip in catalog["chips"]:
        parts.append("<tr>")
        parts.append(f"<td>{html.escape(chip['name'])}</td>")
        parts.append(f"<td>{html.escape(chip['kind'])}</td>")
        parts.append(f"<td>{html.escape(chip['vendor'])}</td>")
        for column in catalog["columns"]:
            cell = cells.get((chip["sku_id"], column["id"])) or default_cell(
                chip, column)
            if (column.get("kind") == "workload"
                    and cell.get("kind") == "kernel_microbench"):
                cell = default_cell(chip, column)
            parts.append(
                f"<td class='{html.escape(cell['status'])}'>"
                f"{format_cell(cell, html_mode=True)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></body></html>")
    return "\n".join(parts) + "\n"


def build(*, catalog_path, submissions_dir, out_dir, fixture_mode=False):
    catalog = load_json(catalog_path)
    bundles = list(iter_bundles(submissions_dir))
    cells = collect_cells(bundles) if bundles else {}
    md = render_markdown(catalog, cells, fixture_mode=fixture_mode)
    html_text = render_html(catalog, cells, fixture_mode=fixture_mode)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.md").write_text(md, encoding="utf-8")
    (out_dir / "index.html").write_text(html_text, encoding="utf-8")
    matrix = {
        "fixture": fixture_mode,
        "label": FIXTURE_LABEL if fixture_mode else None,
        "chips": [c["sku_id"] for c in catalog["chips"]],
        "columns": [c["id"] for c in catalog["columns"]],
        "cells": [
            {
                "sku_id": sku,
                "column": column,
                **cell,
            }
            for (sku, column), cell in sorted(cells.items())
        ],
    }
    (out_dir / "matrix.json").write_text(
        json.dumps(matrix, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return matrix


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the public chip matrix")
    ap.add_argument("--catalog", default=str(ROOT / "catalog.json"))
    ap.add_argument("--submissions", default=None)
    ap.add_argument("--fixtures", action="store_true",
                    help="build from fixture submissions (FIXTURE DATA)")
    ap.add_argument("--out", default=str(ROOT / "site"))
    args = ap.parse_args(argv)
    if args.fixtures or not args.submissions:
        submissions = args.submissions or str(ROOT / "submissions" / "fixtures")
        fixture_mode = True
    else:
        submissions = args.submissions
        fixture_mode = False
        accepted = list(iter_bundles(submissions))
        if not accepted:
            submissions = str(ROOT / "submissions" / "fixtures")
            fixture_mode = True
    build(
        catalog_path=args.catalog,
        submissions_dir=submissions,
        out_dir=args.out,
        fixture_mode=fixture_mode,
    )
    print(f"wrote {args.out}/index.md")
    print(f"wrote {args.out}/index.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
