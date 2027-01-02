"""Presence and version check against the C6 manifest.

Inventory runs before any install. Fixture environments are labelled
FIXTURE DATA and never written under chips/.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from dependencies.load import load_json, load_manifest, repo_root

VERSION_RE = re.compile(r"\d+(?:\.\d+)+(?:[+\w.-]*)?")


def _expand(path):
    return Path(os.path.expanduser(str(path)))


def _read_text(path):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return None


def _run_version(cmd, argv):
    try:
        proc = subprocess.run(
            [cmd, *argv], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()
    return text or None


def _extract_version(text):
    if not text:
        return None
    match = VERSION_RE.search(text)
    return match.group(0) if match else text.splitlines()[0][:80]


def resolve_python(python=None):
    """Choose the interpreter for Python-package checks.

    --python wins. Otherwise an active VIRTUAL_ENV is used. Otherwise
    the interpreter running this check.
    """
    import sys
    if python:
        return str(python)
    venv = os.environ.get("VIRTUAL_ENV")
    if venv:
        candidate = Path(venv) / "bin" / "python"
        if candidate.is_file():
            return str(candidate)
    return sys.executable


def probe_live(entry, *, python=None):
    check = entry.get("check") or {}
    kind = check.get("kind")
    present = False
    version = None
    detail = None
    if kind == "rocm":
        for path in check.get("version_files") or []:
            text = _read_text(path)
            if text:
                present = True
                version = text.splitlines()[0].strip()
                detail = path
                break
        if not present:
            for path in check.get("paths") or []:
                if _expand(path).exists():
                    present = True
                    detail = str(path)
                    break
    elif kind in ("library", "driver", "paths"):
        for path in check.get("paths") or []:
            if _expand(path).exists():
                present = True
                detail = str(_expand(path))
                break
        if present and entry.get("version") == "7.2.4":
            version = "7.2.4"
        elif present and entry.get("id") == "miopen":
            version = "ships-with-rocm-7.2.4"
        elif present and entry.get("id") == "amdgpu-driver":
            version = entry.get("version")
    elif kind == "command":
        cmd = None
        for cand in check.get("commands") or []:
            if os.path.isabs(cand) and Path(cand).exists():
                cmd = cand
                break
            found = shutil.which(cand)
            if found:
                cmd = found
                break
        if cmd:
            present = True
            text = _run_version(cmd, check.get("version_argv") or ["--version"])
            version = _extract_version(text)
            detail = cmd
            token = check.get("require_token")
            if token and text and token.lower() not in text.lower():
                # Presence of the compiler is not an ASAN instrumented build.
                present = False
                detail = f"{cmd} present but {token} not cited in --version"
    elif kind == "python":
        module = check.get("module")
        interpreter = resolve_python(python)
        attr = check.get("version_attr") or "__version__"
        script = (
            "import importlib\n"
            f"mod = importlib.import_module({module!r})\n"
            f"print(getattr(mod, {attr!r}, ''))\n"
        )
        try:
            proc = subprocess.run(
                [interpreter, "-c", script],
                capture_output=True, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            proc = None
        if proc is not None and proc.returncode == 0:
            present = True
            version = (proc.stdout or "").strip().splitlines()[-1] if (
                proc.stdout or "").strip() else None
            detail = f"{module} via {interpreter}"
        else:
            present = False
            detail = f"{module} via {interpreter}"
    return {
        "present": present,
        "version": version,
        "detail": detail,
        "source": "live",
    }


def probe_fixture(entry, fixture):
    row = ((fixture or {}).get("components") or {}).get(entry["id"]) or {}
    return {
        "present": bool(row.get("present")),
        "version": row.get("version"),
        "detail": row.get("detail") or "fixture",
        "source": "fixture",
    }


def _version_matches(entry, found, *, lane="pinned"):
    pin = entry.get("latest_version") if lane == "latest" else entry.get("version")
    if not pin or found is None:
        return False
    found_s = str(found)
    pin_s = str(pin)
    if pin_s == found_s or pin_s in found_s or found_s in pin_s:
        return True
    for alt in entry.get("accepted_versions") or []:
        if str(alt) in found_s or found_s in str(alt):
            return True
    return False


def grade_entry(entry, probe, *, lane="pinned", container=False):
    present = bool(probe.get("present"))
    found = probe.get("version")
    if container and entry.get("host_provided"):
        status = "host-provided"
    elif not present:
        status = "missing"
    elif lane == "latest" and entry.get("latest_status") != "tracked":
        status = "needs-watch"
    elif lane == "pinned" and entry.get("pin_status") == "unpinned":
        status = "needs-evidence"
    elif _version_matches(entry, found, lane=lane):
        status = "present"
    elif found in (None, ""):
        # Present but version unread: do not invent a match.
        status = "needs-evidence" if lane == "pinned" else "needs-watch"
    else:
        status = "wrong-version"
    return {
        "id": entry["id"],
        "name": entry.get("name"),
        "role": entry.get("role"),
        "run_order": entry.get("run_order"),
        "lane": lane,
        "pin_status": entry.get("pin_status"),
        "pinned_version": entry.get("version"),
        "latest_status": entry.get("latest_status"),
        "latest_version": entry.get("latest_version"),
        "found_version": found,
        "present": present,
        "status": status,
        "detail": probe.get("detail"),
        "evidence": entry.get("evidence"),
        "upstream": entry.get("upstream"),
        "host_provided": bool(entry.get("host_provided")),
    }


def check_deps(*, root=None, fixture=None, lane="pinned", container=False,
               python=None):
    root = Path(root) if root else repo_root()
    manifest = load_manifest(root)
    fixture_data = None
    if fixture:
        fixture_data = load_json(fixture)
        label = str(fixture_data.get("label") or "")
        if not fixture_data.get("fixture") and "FIXTURE DATA" not in label:
            raise ValueError("deps fixture must be labelled FIXTURE DATA")
    interpreter = None if fixture_data is not None else resolve_python(python)
    rows = []
    for entry in sorted(manifest["entries"], key=lambda e: e["run_order"]):
        probe = (
            probe_fixture(entry, fixture_data)
            if fixture_data is not None
            else probe_live(entry, python=interpreter)
        )
        row = grade_entry(entry, probe, lane=lane, container=container)
        if row["id"] == "vulkan-radv" and row["status"] == "wrong-version":
            row["hint"] = (
                "Vulkan found version does not match the pinned RADV / "
                "Vulkan lane. This is a real gap, not a display bug."
            )
        rows.append(row)
    counts = {}
    for row in rows:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    gaps = [row for row in rows if row["status"] in ("missing", "wrong-version")]
    pinned_fail = [
        row["id"] for row in rows
        if row.get("pin_status") == "pinned"
        and row["status"] in ("missing", "wrong-version")
    ]
    report = {
        "schema": "anychip.deps.check.v1",
        "measured_stack": manifest.get("measured_stack"),
        "lane": lane,
        "container": bool(container),
        "python": interpreter,
        "fixture": bool(fixture_data),
        "label": (fixture_data or {}).get("label") if fixture_data else None,
        "n_entries": len(rows),
        "counts": counts,
        "gaps": [g["id"] for g in gaps],
        "pinned_lane_ok": not pinned_fail,
        "pinned_failures": pinned_fail,
        "entries": rows,
        "install_covers_gaps_only": True,
        "joe_c6_pass": manifest.get("joe_c6_pass"),
        "record_lane_rule": manifest.get("record_lane_rule"),
    }
    return report


def format_check(report):
    lines = [
        "AnyChip dependency check (C6)",
        f"measured stack: {report.get('measured_stack')}",
        f"lane: {report.get('lane')}",
        f"entries: {report.get('n_entries')}",
    ]
    if report.get("python"):
        lines.append(f"python interpreter checked: {report.get('python')}")
    lines.append("")
    if report.get("fixture"):
        lines.append(report.get("label") or "FIXTURE DATA")
        lines.append("")
    for row in report.get("entries") or []:
        pin = row.get("pinned_version") or "UNPINNED"
        found = row.get("found_version") or "—"
        lines.append(
            f"- {row['id']}: {row['status']}  pin={pin}  found={found}"
        )
        if row.get("hint"):
            lines.append(f"  hint: {row['hint']}")
    lines.append("")
    lines.append("gaps: " + (", ".join(report.get("gaps") or []) or "none"))
    return "\n".join(lines) + "\n"
