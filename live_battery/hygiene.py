"""Redact submission text and keep result files under the guard size cap."""
from __future__ import annotations

import getpass
import gzip
import json
import os
import re
from pathlib import Path

SIZE_CAP_BYTES = 1048576
_HOME_RE = re.compile(r"(?:/home/|/Users/)[^/\s\"']+")
_USER_ENV = ("USER", "LOGNAME", "USERNAME")


def _usernames():
    names = set()
    for key in _USER_ENV:
        value = os.environ.get(key)
        if value and value not in ("root",):
            names.add(value)
    try:
        user = getpass.getuser()
    except Exception:
        user = None
    if user and user not in ("root",):
        names.add(user)
    home = os.path.expanduser("~")
    if home and home not in ("/", "~"):
        names.add(Path(home).name)
    return {n for n in names if n and n not in (".", "/")}


def redact_text(text):
    """Replace home directories and the current username."""
    if text is None:
        return None
    out = str(text)
    home = os.path.expanduser("~")
    if home and home not in ("/", "~"):
        out = out.replace(home, "~")
    out = _HOME_RE.sub("~", out)
    for name in sorted(_usernames(), key=len, reverse=True):
        if len(name) < 2:
            continue
        out = re.sub(rf"\b{re.escape(name)}\b", "[user]", out)
    return out


def redact_obj(value):
    if isinstance(value, dict):
        return {redact_text(k) if isinstance(k, str) else k: redact_obj(v)
                for k, v in value.items()}
    if isinstance(value, list):
        return [redact_obj(v) for v in value]
    if isinstance(value, str):
        return redact_text(value)
    return value


def compact_run_summary(summary, rows=None):
    """Small JSON summary: stage, counts, duration, power samples."""
    rows = list(rows or [])
    cells = [r for r in rows if r.get("kind") == "cell"]
    counts = {
        "measured": 0,
        "emulated": 0,
        "needs_emulation": 0,
        "not_applicable": 0,
        "wall": 0,
    }
    for row in cells:
        status = row.get("status")
        path = row.get("run_path")
        if status == "not-applicable" or path == "not-applicable":
            counts["not_applicable"] += 1
        elif status in ("needs-emulation", "skipped"):
            counts["needs_emulation"] += 1
        elif status == "wall":
            counts["wall"] += 1
        elif status == "emulated" or (status == "ok" and path == "emulated"):
            counts["emulated"] += 1
        elif status == "ok":
            counts["measured"] += 1
        else:
            counts["wall"] += 1
    payload = {
        "schema": "anychip.battery.live-summary.v1",
        "stage": summary.get("stage") or ("full" if not summary.get("quick") else "stage-0"),
        "job_id": summary.get("job_id"),
        "device": summary.get("device"),
        "device_name": summary.get("device_name"),
        "device_pci": summary.get("device_pci"),
        "gfx_id": summary.get("gfx_id"),
        "n_cells": summary.get("n_cells"),
        "n_results": summary.get("n_results"),
        "counts": counts,
        "duration_s": summary.get("duration_s"),
        "power_samples": summary.get("power_samples") or 0,
        "power_unavailable": summary.get("power_unavailable"),
        "power_w_avg": summary.get("power_w_avg"),
        "power_cell_note": summary.get("power_cell_note"),
        "rep_policy": summary.get("rep_policy"),
        "warmup": summary.get("warmup"),
        "timed_reps": summary.get("timed_reps"),
        "torch_version": summary.get("torch_version"),
        "hip_version": summary.get("hip_version"),
        "quick": bool(summary.get("quick")),
        "dry_run": bool(summary.get("dry_run")),
        "stopped": bool(summary.get("stopped")),
    }
    return redact_obj(payload)


def write_submission_artifacts(out_dir, summary, rows=None):
    """Write compact summary.json and optional gzip of cell rows.

    Both files stay under SIZE_CAP_BYTES. Raw multi-megabyte text is
    not written for submission.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = [redact_obj(r) for r in (rows or [])]
    compact = compact_run_summary(summary, rows)
    summary_path = out / "summary.json"
    blob = json.dumps(compact, indent=2, sort_keys=True) + "\n"
    if len(blob.encode("utf-8")) > SIZE_CAP_BYTES:
        compact = {
            "schema": compact["schema"],
            "stage": compact["stage"],
            "counts": compact["counts"],
            "note": "summary truncated to the submission size cap",
        }
        blob = json.dumps(compact, indent=2, sort_keys=True) + "\n"
    summary_path.write_text(blob, encoding="utf-8")

    todo = emulation_todo(rows)
    todo_path = out / "emulation-todo.json"
    todo_path.write_text(
        json.dumps(redact_obj(todo), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    gz_path = out / "results.jsonl.gz"
    raw = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
    compressed = gzip.compress(raw.encode("utf-8"), compresslevel=9)
    if len(compressed) > SIZE_CAP_BYTES:
        # Keep a capped prefix of cell rows rather than a multi-MB dump.
        kept = []
        for row in rows:
            kept.append(row)
            trial = gzip.compress(
                "".join(json.dumps(r, sort_keys=True) + "\n" for r in kept)
                .encode("utf-8"),
                compresslevel=9,
            )
            if len(trial) > SIZE_CAP_BYTES:
                kept.pop()
                break
        compressed = gzip.compress(
            "".join(json.dumps(r, sort_keys=True) + "\n" for r in kept)
            .encode("utf-8"),
            compresslevel=9,
        )
        compact["results_truncated"] = True
        compact["results_kept"] = len(kept)
        summary_path.write_text(
            json.dumps(redact_obj(compact), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    gz_path.write_bytes(compressed)
    return {
        "summary": str(summary_path),
        "results_gz": str(gz_path),
        "emulation_todo": str(todo_path),
        "summary_bytes": summary_path.stat().st_size,
        "results_gz_bytes": gz_path.stat().st_size,
    }


def emulation_todo(rows):
    """Compact to-do list of formats with no native or verified emulation path."""
    counts = {}
    reasons = {}
    executors = []
    for row in rows or []:
        if row.get("needs_executor"):
            executors.append({
                "cell_id": row.get("cell_id"),
                "format": row.get("format"),
                "requested_layout": row.get("requested_layout"),
                "physical_layout": row.get("physical_layout"),
                "executor": row.get("needs_executor"),
                "reason": row.get("needs_executor_reason") or row.get("wall_reason"),
            })
        if row.get("kind") != "cell":
            continue
        if row.get("status") not in ("needs-emulation", "skipped"):
            continue
        if row.get("status") == "not-applicable" or row.get("run_path") == "not-applicable":
            continue
        fmt = row.get("format") or "unknown"
        counts[fmt] = counts.get(fmt, 0) + 1
        reasons[fmt] = row.get("wall_reason") or reasons.get(fmt)
    return {
        "schema": "anychip.battery.emulation-todo.v1",
        "reason": "no native path and no verified emulation yet",
        "formats": [
            {"format": fmt, "cells": counts[fmt], "reason": reasons.get(fmt)}
            for fmt in sorted(counts)
        ],
        "n_formats": len(counts),
        "n_cells": sum(counts.values()),
        "needs_executor": executors,
    }
