#!/usr/bin/env python3
"""Driver/stack regression tracking.

Usage:
  anychip regress --a <run> --b <run>
  anychip regress --a <run> --b <run> --noise 0.05 --json
  anychip regress --stale
  python3 regress.py --a tests/fixtures/regress/stack-a.json \\
      --b tests/fixtures/regress/stack-b.json

Loads sentinel (or full) results recorded on stack A and stack B and
emits a diff: N cells slower, M faster/fixed, K changed verdict.
Noise threshold is configurable. Each cell carries boundary fields
(device, driver, ROCm, clang, shape, date). Output is Markdown + JSON.

Verdict expiry: every verdict/finding is tied to upstream.lock.json
stack versions. When the current lock differs from the stack a
verdict was measured on, the verdict is STALE.

BLOCKED is not a status. Fixture runs are labelled as fixtures and
are not measurements. Nothing here posts upstream.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

DEFAULT_NOISE = 0.05
LOCK_NAME = "upstream.lock.json"
SENTINEL_JSON = "campaigns/sentinel-set.json"
SENTINEL_MD = "campaigns/SENTINEL-SET.md"
LEDGER_NAME = "findings-ledger.json"
BOUNDARY_KEYS = ("device", "driver", "rocm", "clang", "shape", "date")
STACK_KEYS = ("rocm", "driver", "clang", "hipblaslt_tables_sha256",
              "rocm_libraries", "host_kernel", "host_cpu")
PASSING_VERDICTS = frozenset({
    "PASS", "MATCH", "BEATS", "HOLDS", "ok", "OK", "FIXED",
})
FAILING_VERDICTS = frozenset({
    "FAIL", "MISSES", "wall", "crash", "hang", "timeout",
})

ROOT_CANDIDATES = (
    Path(__file__).resolve().parent,
    Path.cwd(),
)


def repo_root():
    env = os.environ.get("ANYCHIP_ROOT")
    if env:
        return Path(env)
    for cand in ROOT_CANDIDATES:
        if (cand / LOCK_NAME).is_file():
            return cand
    return Path(__file__).resolve().parent


def _read_json(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _read_text(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def load_lock(root=None):
    root = Path(root) if root else repo_root()
    return _read_json(root / LOCK_NAME)


def stack_from_lock(lock):
    """Canonical stack identity recorded in upstream.lock.json."""
    rocm = lock.get("rocm") or {}
    host = lock.get("host") or {}
    trees = lock.get("source_trees") or {}
    clang = (trees.get("staging-llvm") or {}).get("clang")
    libs = (trees.get("rocm-libraries-pristine") or {}).get("commit")
    return {
        "rocm": rocm.get("version"),
        "driver": rocm.get("driver"),
        "clang": None if clang is None else str(clang),
        "hipblaslt_tables_sha256": lock.get("hipblaslt_tables_sha256"),
        "rocm_libraries": libs,
        "host_kernel": host.get("kernel"),
        "host_cpu": host.get("cpu"),
        "lock": LOCK_NAME,
        "lock_generated": lock.get("generated"),
    }


def normalize_driver(value):
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    text = re.sub(r"\s*\(.*\)\s*", " ", text).strip()
    text = re.sub(r"\s+", " ", text)
    return text or None


def normalize_stack_value(key, value):
    if value is None:
        return None
    if key == "driver":
        return normalize_driver(value)
    if key == "clang":
        return str(value).strip()
    return str(value).strip()


def stack_pin_from_record(record, *, lock=None):
    """Recover the stack a verdict/finding/cell was measured on."""
    record = record or {}
    pin = {}
    explicit = record.get("stack") or record.get("measured_on") or {}
    if isinstance(explicit, str):
        explicit = {"note": explicit}
    boundary = record.get("boundary") or {}
    for key in STACK_KEYS:
        value = explicit.get(key)
        if value is None and key in ("rocm", "driver", "clang"):
            value = boundary.get(key)
        if value is None and key in record:
            value = record.get(key)
        if value is not None:
            pin[key] = value
    if record.get("upstream_lock") and "rocm" not in pin:
        match = re.search(r"ROCm\s+([0-9][0-9.]*)", str(record["upstream_lock"]))
        if match:
            pin["rocm"] = match.group(1)
    evidence = record.get("evidence") or boundary.get("source_record")
    if lock and evidence == LOCK_NAME:
        locked = stack_from_lock(lock)
        for key in STACK_KEYS:
            if pin.get(key) is None and locked.get(key) is not None:
                pin[key] = locked[key]
    if not pin.get("host_cpu") and record.get("kind") == "cpu":
        device = boundary.get("device") or record.get("device")
        if device:
            pin["host_cpu"] = device
    pin["source"] = (
        explicit.get("lock")
        or record.get("source_record")
        or evidence
        or LOCK_NAME
    )
    return pin


def identity_fields(stack):
    out = {}
    for key in STACK_KEYS:
        value = normalize_stack_value(key, (stack or {}).get(key))
        if value is not None:
            out[key] = value
    return out


def judge_stale(measured_stack, current_stack):
    """STALE when the current lock differs from the measured stack.

    Compared fields: rocm, driver, clang, hipblaslt_tables_sha256,
    rocm_libraries, host_kernel, host_cpu. A field is compared only
    when both sides carry it. Driver strings are normalised by
    dropping a parenthetical suffix so ``in-tree amdgpu`` matches
    ``in-tree amdgpu (ROCm 7.2.4 usecase install)``.

    A measured verdict with no recoverable stack pin is STALE: it is
    not tied to upstream.lock.json.
    """
    measured = identity_fields(measured_stack)
    current = identity_fields(current_stack)
    diffs = []
    compared = 0
    for key in STACK_KEYS:
        if key not in measured or key not in current:
            continue
        compared += 1
        if measured[key] != current[key]:
            diffs.append({
                "field": key,
                "measured": (measured_stack or {}).get(key),
                "current": (current_stack or {}).get(key),
            })
    if compared == 0:
        return {
            "stale": True,
            "expiry": "STALE",
            "reason": "no stack pin tied to upstream.lock.json",
            "diffs": [],
        }
    if diffs:
        fields = ", ".join(d["field"] for d in diffs)
        return {
            "stale": True,
            "expiry": "STALE",
            "reason": f"current lock differs on {fields}",
            "diffs": diffs,
        }
    return {
        "stale": False,
        "expiry": "current",
        "reason": "measured stack matches upstream.lock.json",
        "diffs": [],
    }


def apply_expiry(record, current_stack, *, lock=None, measured=True):
    """Attach stack pin + STALE flag to one verdict/finding/row."""
    pin = stack_pin_from_record(record, lock=lock)
    if not measured:
        record["stack"] = pin
        record["stale"] = False
        record["expiry"] = "unmeasured"
        record["stale_reason"] = "no measurement to expire"
        return record
    judged = judge_stale(pin, current_stack)
    record["stack"] = pin
    record["stale"] = judged["stale"]
    record["expiry"] = judged["expiry"]
    record["stale_reason"] = judged["reason"]
    record["stale_diffs"] = judged["diffs"]
    return record


def load_sentinel_set(root=None):
    root = Path(root) if root else repo_root()
    path = root / SENTINEL_JSON
    if path.is_file():
        data = _read_json(path)
        sentinels = list(data.get("sentinels") or [])
        if len(sentinels) != 9:
            raise ValueError(
                f"{SENTINEL_JSON} must carry the 9-item sentinel set, "
                f"found {len(sentinels)}")
        return data
    # Fallback: parse the markdown table ids if the JSON is absent.
    text = _read_text(root / SENTINEL_MD)
    ids = re.findall(r"^\| (S[1-9]) \|", text, flags=re.M)
    if ids != [f"S{i}" for i in range(1, 10)]:
        raise ValueError("SENTINEL-SET.md does not list S1–S9")
    return {
        "source": SENTINEL_MD,
        "sentinels": [{"id": sid} for sid in ids],
    }


def sentinel_ids(root=None):
    data = load_sentinel_set(root)
    return [item["id"] for item in data.get("sentinels") or []]


def sentinel_cells(root=None):
    """Scheduler-facing cell list for the 9-item set."""
    data = load_sentinel_set(root)
    cells = []
    for item in data.get("sentinels") or []:
        cells.append({
            "id": f"sentinel-set/{item['id']}",
            "sentinel_id": item["id"],
            "format": "sentinel",
            "family": "sentinel_set",
            "size": 64,
            "layout": "NN",
            "shape": item.get("shape"),
            "pilot_size": 64,
            "full_size": 64,
            "pilot_reps": 1,
            "full_reps": 1,
            "depth": "shallow",
            "value_tags": ["sentinel_set", item["id"]],
            "check": item.get("check"),
            "findings": list(item.get("findings") or []),
        })
    return cells


def _boundary_from(cell, run_stack):
    boundary = dict(cell.get("boundary") or {})
    run_stack = run_stack or {}
    for key in BOUNDARY_KEYS:
        if boundary.get(key) is None:
            if key == "shape":
                boundary[key] = cell.get("shape") or run_stack.get("shape")
            else:
                boundary[key] = cell.get(key) or run_stack.get(key)
    return {key: boundary.get(key) for key in BOUNDARY_KEYS}


def _normalize_cell(cell, run_stack, sentinel_meta=None):
    meta = sentinel_meta or {}
    higher = cell.get("higher_is_better")
    if higher is None:
        higher = meta.get("higher_is_better", True)
    return {
        "id": cell.get("id") or cell.get("cell_id"),
        "verdict": cell.get("verdict") or cell.get("status"),
        "metric": cell.get("metric"),
        "unit": cell.get("unit") or meta.get("unit"),
        "higher_is_better": bool(higher),
        "sentinel": cell.get("sentinel", True if meta else cell.get("id") in
                             {f"S{i}" for i in range(1, 10)}),
        "boundary": _boundary_from(cell, run_stack),
        "findings": list(cell.get("findings") or meta.get("findings") or []),
    }


def load_run(path, *, root=None):
    """Load a recorded run from a JSON file or a directory."""
    path = Path(path)
    if path.is_dir():
        for name in ("run.json", "results.json", "sentinel.json"):
            candidate = path / name
            if candidate.is_file():
                path = candidate
                break
        else:
            jsonl = path / "results.jsonl"
            if jsonl.is_file():
                return _load_jsonl_run(jsonl, root=root)
            raise FileNotFoundError(f"no recorded run in {path}")
    data = _read_json(path)
    if isinstance(data, list):
        data = {"cells": data, "stack": {}, "run_id": path.stem}
    cells_in = data.get("cells") or data.get("results") or []
    run_stack = data.get("stack") or {}
    sentinels = {item["id"]: item for item in
                 (load_sentinel_set(root).get("sentinels") or [])}
    cells = []
    for raw in cells_in:
        cid = raw.get("id") or raw.get("cell_id")
        meta = sentinels.get(cid) or sentinels.get(
            str(cid).split("/")[-1] if cid else "")
        cells.append(_normalize_cell(raw, run_stack, meta))
    return {
        "path": str(path),
        "run_id": data.get("run_id") or path.stem,
        "fixture": bool(data.get("fixture")),
        "label": data.get("label"),
        "kind": data.get("kind") or "full",
        "stack": run_stack,
        "cells": cells,
    }


def _load_jsonl_run(path, *, root=None):
    cells = []
    stack = {}
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get("kind") not in (None, "cell", "sentinel",
                                       "sentinel_set"):
                continue
            boundary = row.get("boundary") or {}
            if not stack:
                stack = {
                    "device": boundary.get("device"),
                    "driver": boundary.get("driver"),
                    "rocm": boundary.get("rocm"),
                    "clang": boundary.get("clang"),
                    "date": boundary.get("date"),
                }
            cells.append({
                "id": row.get("cell_id") or row.get("id"),
                "verdict": row.get("status") or row.get("verdict"),
                "metric": row.get("metric"),
                "unit": row.get("unit"),
                "higher_is_better": row.get("higher_is_better", True),
                "boundary": boundary,
                "sentinel": row.get("kind") in ("sentinel", "sentinel_set"),
            })
    return load_run_from_obj({
        "run_id": Path(path).parent.name,
        "kind": "full",
        "stack": stack,
        "cells": cells,
        "fixture": False,
    }, path=path, root=root)


def load_run_from_obj(data, *, path="memory", root=None):
    tmp = {
        "path": str(path),
        "run_id": data.get("run_id") or "memory",
        "fixture": bool(data.get("fixture")),
        "label": data.get("label"),
        "kind": data.get("kind") or "full",
        "stack": data.get("stack") or {},
        "cells": [],
    }
    sentinels = {item["id"]: item for item in
                 (load_sentinel_set(root).get("sentinels") or [])}
    for raw in data.get("cells") or []:
        cid = raw.get("id") or raw.get("cell_id")
        meta = sentinels.get(cid)
        tmp["cells"].append(_normalize_cell(raw, tmp["stack"], meta))
    return tmp


def _as_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def relative_delta(a, b):
    fa, fb = _as_float(a), _as_float(b)
    if fa is None or fb is None:
        return None
    if fa == 0:
        if fb == 0:
            return 0.0
        return None
    return (fb - fa) / abs(fa)


def _verdict_fixed(a_verdict, b_verdict):
    if a_verdict is None or b_verdict is None:
        return False
    return (str(a_verdict) in FAILING_VERDICTS
            and str(b_verdict) in PASSING_VERDICTS)


def classify_cell(cell_a, cell_b, *, noise=DEFAULT_NOISE):
    """Classify one paired cell. Counts may overlap across buckets."""
    flags = {
        "slower": False,
        "faster_or_fixed": False,
        "changed_verdict": False,
        "within_noise": False,
        "missing": False,
        "unchanged": False,
    }
    if cell_a is None or cell_b is None:
        flags["missing"] = True
        return flags, None
    a_verdict = cell_a.get("verdict")
    b_verdict = cell_b.get("verdict")
    if a_verdict != b_verdict:
        flags["changed_verdict"] = True
    if _verdict_fixed(a_verdict, b_verdict):
        flags["faster_or_fixed"] = True
    higher = cell_a.get("higher_is_better")
    if higher is None:
        higher = cell_b.get("higher_is_better", True)
    delta = relative_delta(cell_a.get("metric"), cell_b.get("metric"))
    if delta is None:
        if not flags["changed_verdict"] and not flags["faster_or_fixed"]:
            flags["unchanged"] = True
        return flags, delta
    if abs(delta) <= float(noise):
        flags["within_noise"] = True
        if not flags["changed_verdict"] and not flags["faster_or_fixed"]:
            flags["unchanged"] = True
        return flags, delta
    improved = delta > 0 if higher else delta < 0
    if improved:
        flags["faster_or_fixed"] = True
    else:
        flags["slower"] = True
    return flags, delta


def _index_cells(run, *, sentinel_only, ids):
    out = {}
    idset = set(ids)
    for cell in run.get("cells") or []:
        cid = cell.get("id")
        if not cid:
            continue
        short = str(cid).split("/")[-1]
        if sentinel_only and cid not in idset and short not in idset:
            continue
        key = short if short in idset else cid
        out[key] = cell
    return out


def diff_runs(run_a, run_b, *, noise=DEFAULT_NOISE, sentinel_only=True,
              root=None):
    ids = sentinel_ids(root)
    map_a = _index_cells(run_a, sentinel_only=sentinel_only, ids=ids)
    map_b = _index_cells(run_b, sentinel_only=sentinel_only, ids=ids)
    keys = []
    for key in list(ids) + sorted(set(map_a) | set(map_b)):
        if key not in keys and (key in map_a or key in map_b):
            if sentinel_only and key not in ids:
                continue
            keys.append(key)
    if not sentinel_only:
        for key in sorted(set(map_a) | set(map_b)):
            if key not in keys:
                keys.append(key)

    rows = []
    n_slower = n_faster = n_changed = n_noise = n_missing = 0
    for key in keys:
        cell_a = map_a.get(key)
        cell_b = map_b.get(key)
        flags, delta = classify_cell(cell_a, cell_b, noise=noise)
        if flags["slower"]:
            n_slower += 1
        if flags["faster_or_fixed"]:
            n_faster += 1
        if flags["changed_verdict"]:
            n_changed += 1
        if flags["within_noise"]:
            n_noise += 1
        if flags["missing"]:
            n_missing += 1
        boundary_a = (cell_a or {}).get("boundary") or {}
        boundary_b = (cell_b or {}).get("boundary") or {}
        rows.append({
            "id": key,
            "a": None if cell_a is None else {
                "verdict": cell_a.get("verdict"),
                "metric": cell_a.get("metric"),
                "unit": cell_a.get("unit"),
                "boundary": boundary_a,
            },
            "b": None if cell_b is None else {
                "verdict": cell_b.get("verdict"),
                "metric": cell_b.get("metric"),
                "unit": cell_b.get("unit"),
                "boundary": boundary_b,
            },
            "delta": delta,
            "flags": flags,
            "boundary_a": boundary_a,
            "boundary_b": boundary_b,
        })

    fixture = bool(run_a.get("fixture") or run_b.get("fixture"))
    summary = {
        "slower": n_slower,
        "faster_or_fixed": n_faster,
        "changed_verdict": n_changed,
        "within_noise": n_noise,
        "missing": n_missing,
        "cells": len(rows),
        "text": (
            f"{n_slower} cells slower, {n_faster} faster/fixed, "
            f"{n_changed} changed verdict"
        ),
    }
    return {
        "schema": 1,
        "fixture": fixture,
        "label": (
            "FIXTURE DATA - not a real measurement"
            if fixture else None
        ),
        "noise": float(noise),
        "sentinel_only": bool(sentinel_only),
        "a": {
            "run_id": run_a.get("run_id"),
            "path": run_a.get("path"),
            "stack": run_a.get("stack"),
            "fixture": run_a.get("fixture"),
            "label": run_a.get("label"),
        },
        "b": {
            "run_id": run_b.get("run_id"),
            "path": run_b.get("path"),
            "stack": run_b.get("stack"),
            "fixture": run_b.get("fixture"),
            "label": run_b.get("label"),
        },
        "summary": summary,
        "cells": rows,
        "rule": (
            "A cell is slower or faster/fixed when the relative metric "
            "move exceeds the noise threshold. Direction follows "
            "higher_is_better. A failing verdict that becomes passing "
            "counts as faster/fixed. A verdict string change counts as "
            "changed verdict. BLOCKED is not a status."
        ),
    }


def render_markdown(diff):
    lines = ["# Stack regression diff", ""]
    if diff.get("fixture"):
        lines.append("**FIXTURE DATA — not a real measurement.**")
        lines.append("")
        if (diff.get("a") or {}).get("label"):
            lines.append(f"- A: {diff['a']['label']}")
        if (diff.get("b") or {}).get("label"):
            lines.append(f"- B: {diff['b']['label']}")
        lines.append("")
    lines.append(f"- Run A: `{diff['a'].get('run_id')}` ({diff['a'].get('path')})")
    lines.append(f"- Run B: `{diff['b'].get('run_id')}` ({diff['b'].get('path')})")
    stack_a = diff["a"].get("stack") or {}
    stack_b = diff["b"].get("stack") or {}
    lines.append(
        f"- Stack A: device={stack_a.get('device')}; driver={stack_a.get('driver')}; "
        f"rocm={stack_a.get('rocm')}; clang={stack_a.get('clang')}; "
        f"date={stack_a.get('date')}")
    lines.append(
        f"- Stack B: device={stack_b.get('device')}; driver={stack_b.get('driver')}; "
        f"rocm={stack_b.get('rocm')}; clang={stack_b.get('clang')}; "
        f"date={stack_b.get('date')}")
    lines.append(f"- Noise threshold: {diff.get('noise')}")
    lines.append(
        f"- Scope: {'sentinel set' if diff.get('sentinel_only') else 'full results'}")
    lines.append("")
    lines.append(f"**{diff['summary']['text']}**")
    lines.append("")
    lines.append(
        "| Cell | A verdict | A metric | B verdict | B metric | Delta | Flags |")
    lines.append("|---|---|---|---|---|---|---|")
    for row in diff.get("cells") or []:
        a = row.get("a") or {}
        b = row.get("b") or {}
        flags = [name for name, on in (row.get("flags") or {}).items() if on]
        delta = row.get("delta")
        delta_s = "—" if delta is None else f"{delta:.6g}"
        lines.append(
            f"| {row['id']} | {a.get('verdict')} | {a.get('metric')} | "
            f"{b.get('verdict')} | {b.get('metric')} | {delta_s} | "
            f"{', '.join(flags) or 'unchanged'} |")
    lines.append("")
    lines.append("Boundary fields:")
    lines.append("")
    for row in diff.get("cells") or []:
        for side, boundary in (("A", row.get("boundary_a") or {}),
                               ("B", row.get("boundary_b") or {})):
            lines.append(
                f"- `{row['id']}` {side}: device={boundary.get('device')}; "
                f"driver={boundary.get('driver')}; rocm={boundary.get('rocm')}; "
                f"clang={boundary.get('clang')}; shape={boundary.get('shape')}; "
                f"date={boundary.get('date')}")
    lines.append("")
    lines.append(diff.get("rule") or "")
    return "\n".join(lines).rstrip() + "\n"


def load_findings(root=None):
    root = Path(root) if root else repo_root()
    return _read_json(root / LEDGER_NAME)


def expire_findings(ledger, lock):
    current = stack_from_lock(lock)
    ledger_stack = ledger.get("stack") or ledger.get("measured_on") or current
    entries = []
    n_stale = 0
    for entry in ledger.get("entries") or []:
        rec = dict(entry)
        if not rec.get("measured_on") and not rec.get("stack"):
            rec["measured_on"] = dict(ledger_stack)
        apply_expiry(rec, current, lock=lock, measured=True)
        if rec.get("stale"):
            n_stale += 1
        entries.append(rec)
    return {
        "schema": ledger.get("schema"),
        "current_stack": current,
        "stale": n_stale,
        "entries": entries,
        "rule": (
            "A finding is STALE when upstream.lock.json differs from the "
            "stack the finding was measured on."
        ),
    }


def expire_report_rows(rows, lock, *, sku_kind=None):
    current = stack_from_lock(lock)
    stale_ids = []
    for row in rows:
        measured = row.get("measured") is not None
        if sku_kind == "cpu":
            boundary = row.setdefault("boundary", {})
            device = boundary.get("device") or ""
            host_cpu = current.get("host_cpu") or ""
            if host_cpu and (not device or host_cpu in device or "9900" in device):
                row["kind"] = "cpu"
                if measured and not device:
                    boundary["device"] = host_cpu
        apply_expiry(row, current, lock=lock, measured=measured)
        if row.get("stale"):
            stale_ids.append(row.get("id"))
    return stale_ids


def stale_report(root=None):
    root = Path(root) if root else repo_root()
    lock = load_lock(root)
    current = stack_from_lock(lock)
    ledger = expire_findings(load_findings(root), lock)
    reports = []
    reports_dir = root / "reports"
    # Report-card rows are regenerated live so expiry tracks the lock.
    try:
        import report_card
        for device in ("gfx1201", "gfx1010", "9900x3d"):
            report = report_card.build_report(device, root=root)
            stale_rows = [r for r in report.get("rows") or [] if r.get("stale")]
            reports.append({
                "sku": report.get("sku_id"),
                "stale": len(stale_rows),
                "rows": [
                    {
                        "id": r.get("id"),
                        "verdict": r.get("verdict"),
                        "expiry": r.get("expiry"),
                        "stale_reason": r.get("stale_reason"),
                        "stack": r.get("stack"),
                    }
                    for r in stale_rows
                ],
            })
    except Exception as exc:  # pragma: no cover - defensive
        reports.append({"error": str(exc)})
    return {
        "current_stack": current,
        "findings": ledger,
        "reports": reports,
        "reports_dir": str(reports_dir),
    }


def render_stale_markdown(payload):
    lines = [
        "# Verdict expiry",
        "",
        "A verdict or finding is STALE when `upstream.lock.json` differs "
        "from the stack it was measured on.",
        "",
        f"- Current ROCm: {payload['current_stack'].get('rocm')}",
        f"- Current driver: {payload['current_stack'].get('driver')}",
        f"- Current clang: {payload['current_stack'].get('clang')}",
        "",
        f"Findings STALE: {payload['findings'].get('stale')}",
        "",
    ]
    for report in payload.get("reports") or []:
        if report.get("error"):
            lines.append(f"- report error: {report['error']}")
            continue
        lines.append(
            f"- {report.get('sku')}: {report.get('stale')} stale verdicts")
        for row in report.get("rows") or []:
            lines.append(
                f"  - `{row.get('id')}` {row.get('verdict')} "
                f"**STALE** ({row.get('stale_reason')})")
    return "\n".join(lines).rstrip() + "\n"


def write_outputs(diff, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md_path = out / "regress-diff.md"
    json_path = out / "regress-diff.json"
    md_path.write_text(render_markdown(diff), encoding="utf-8")
    json_path.write_text(
        json.dumps(diff, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return md_path, json_path


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Diff two recorded stack runs, or list STALE verdicts")
    ap.add_argument("--a", default=None, help="recorded run A (JSON or dir)")
    ap.add_argument("--b", default=None, help="recorded run B (JSON or dir)")
    ap.add_argument("--noise", type=float, default=DEFAULT_NOISE,
                    help="relative noise threshold (default 0.05)")
    ap.add_argument("--full", action="store_true",
                    help="diff full results, not only the sentinel set")
    ap.add_argument("--json", action="store_true",
                    help="print the diff object as JSON")
    ap.add_argument("--out", default=None,
                    help="write Markdown + JSON to this directory")
    ap.add_argument("--stale", action="store_true",
                    help="list verdicts/findings whose stack differs from the lock")
    args = ap.parse_args(argv)

    if args.stale:
        payload = stale_report()
        if args.json:
            print(json.dumps(payload, indent=2, sort_keys=True, default=str))
        else:
            sys.stdout.write(render_stale_markdown(payload))
        return 0

    if not args.a or not args.b:
        print("anychip regress: --a and --b are required unless --stale",
              file=sys.stderr)
        return 2
    try:
        run_a = load_run(args.a)
        run_b = load_run(args.b)
        diff = diff_runs(
            run_a, run_b, noise=args.noise, sentinel_only=not args.full)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        print(f"anychip regress: {exc}", file=sys.stderr)
        return 2
    for row in diff.get("cells") or []:
        for side in ("a", "b"):
            verdict = ((row.get(side) or {}).get("verdict"))
            if verdict == "BLOCKED":
                print("anychip regress: BLOCKED leaked into the diff",
                      file=sys.stderr)
                return 2
    if args.out:
        write_outputs(diff, args.out)
    if args.json:
        print(json.dumps(diff, indent=2, sort_keys=True))
    else:
        sys.stdout.write(render_markdown(diff))
    return 0


if __name__ == "__main__":
    sys.exit(main())
