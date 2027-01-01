"""Per-format ledgers. BLOCKED is not a status; walls are results.

Status vocabulary: QUEUED, RUNNING, DONE, ANSWERED, NOT-RUNNABLE.
Every Phase 12 row stays UNVERIFIED until a live run. FP8 campaign
DONE/ANSWERED/NOT-RUNNABLE values are historical campaign status,
not Phase 12 measurements.
"""
from __future__ import annotations

import json
from pathlib import Path

from questions.catalog import load_catalog, parse_ledger
from questions.expand import expand_format
from questions.paths import repo_root
from questions.walls import resolve_fp8_blocked

LEDGER_STATUSES = ("QUEUED", "RUNNING", "DONE", "ANSWERED", "NOT-RUNNABLE")
HOME_FORMATS = frozenset({"fp8_e4m3", "fp8_e5m2"})


def _historical_status(campaign_status, fmt):
    if fmt not in HOME_FORMATS:
        return "QUEUED"
    if campaign_status == "BLOCKED":
        return "QUEUED"
    if campaign_status in LEDGER_STATUSES:
        return campaign_status
    return "QUEUED"


def build_ledger(fmt, *, catalog=None, expansion=None, root=None):
    root = Path(root) if root else repo_root()
    catalog = catalog or load_catalog(root=root)
    expansion = expansion or expand_format(fmt, catalog=catalog)
    fmt = expansion["format"]
    walls = {}
    if fmt in HOME_FORMATS:
        resolved = resolve_fp8_blocked(root=root)
        walls = {row["id"]: row for row in resolved["rows"]}
    campaign = {}
    if fmt in HOME_FORMATS:
        for row in parse_ledger(root / "campaigns" / "fp8-2000" / "LEDGER.md"):
            campaign[row["id"]] = row

    rows = []
    for item in expansion["questions"]:
        qid = item["id"]
        camp = campaign.get(qid) or {}
        status = _historical_status(camp.get("campaign_status"), fmt)
        wall = walls.get(qid)
        run_path = None
        result = None
        wall_reason = None
        path_note = None
        if wall:
            run_path = wall.get("run_path")
            result = wall.get("result")
            wall_reason = wall.get("wall_reason")
            path_note = wall.get("path_note")
            status = "QUEUED"
        elif camp.get("campaign_status") == "NOT-RUNNABLE" and fmt in HOME_FORMATS:
            status = "NOT-RUNNABLE"
        rows.append({
            "id": qid,
            "format": fmt,
            "family": item["family"],
            "tag": item["tag"],
            "mode": item["mode"],
            "status": status,
            "result": result,
            "run_path": run_path,
            "wall_reason": wall_reason,
            "path_note": path_note,
            "verification": "UNVERIFIED",
            "adaptation_note": item.get("adaptation_note"),
            "campaign_status": camp.get("campaign_status"),
        })
        if rows[-1]["status"] not in LEDGER_STATUSES:
            raise RuntimeError(f"illegal ledger status {rows[-1]['status']!r}")
        if rows[-1]["status"] == "BLOCKED":
            raise RuntimeError("BLOCKED is not a ledger status")

    n_wall = sum(1 for r in rows if r.get("result") == "wall")
    n_path = sum(1 for r in rows if r.get("run_path"))
    return {
        "format": fmt,
        "n": len(rows),
        "rows": rows,
        "n_wall": n_wall,
        "n_path_from_blocked": n_path,
        "source": catalog["source"],
        "label": catalog.get("label"),
        "verification": "UNVERIFIED",
        "policy": "BLOCKED is not a status; walls are results",
        "statuses": list(LEDGER_STATUSES),
    }


def render_ledger_markdown(ledger):
    lines = [
        f"# Question ledger — {ledger['format']}",
        "",
        f"Rows: {ledger['n']}",
        f"Source: {ledger['source']}",
        f"Verification: {ledger['verification']}",
        "BLOCKED is not a status; walls are results.",
        "",
    ]
    if ledger.get("label"):
        lines.append(f"{ledger['label']} — not a live measurement.")
        lines.append("")
    lines.append("| ID | Family | Tag | Mode | Status | Result | Path | Verification | Note |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for row in ledger["rows"]:
        note = row.get("wall_reason") or row.get("path_note") or row.get("adaptation_note") or ""
        note = str(note).replace("|", "/")
        lines.append(
            f"| {row['id']} | {row['family']} | {row['tag']} | {row['mode']} | "
            f"{row['status']} | {row.get('result') or '—'} | "
            f"{row.get('run_path') or '—'} | {row['verification']} | {note} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_ledger(ledger, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    fmt = ledger["format"]
    json_path = out / f"{fmt}.json"
    md_path = out / f"{fmt}.md"
    json_path.write_text(json.dumps(ledger, indent=2, sort_keys=True) + "\n",
                         encoding="utf-8")
    md_path.write_text(render_ledger_markdown(ledger), encoding="utf-8")
    return {"json": str(json_path), "md": str(md_path)}
