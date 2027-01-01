"""Collect a PR diff from git. Reads blobs; does not execute them."""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path


def _git(root, *args):
    return subprocess.check_output(
        ["git", *args], cwd=str(root), stderr=subprocess.DEVNULL)


def _show(root, spec):
    try:
        return _git(root, "show", spec)
    except subprocess.CalledProcessError:
        return None


def collect_changes(root, base, head):
    root = Path(root)
    raw = _git(root, "diff", "--name-status", f"{base}...{head}").decode()
    changes = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        status = parts[0][0]
        path = parts[-1]
        old_path = parts[1] if status == "R" and len(parts) > 2 else path
        new_bytes = None if status == "D" else _show(root, f"{head}:{path}")
        old_bytes = None if status == "A" else _show(root, f"{base}:{old_path}")
        mode = ""
        try:
            ls = _git(root, "ls-tree", head, path).decode().strip()
            mode = ls.split()[0] if ls else ""
        except subprocess.CalledProcessError:
            mode = ""
        def decode(blob):
            if blob is None:
                return None
            if b"\0" in blob[:8192]:
                return None
            return blob.decode("utf-8", errors="replace")
        changes.append({
            "path": path,
            "status": status,
            "content": decode(new_bytes),
            "old_content": decode(old_bytes),
            "content_bytes": new_bytes,
            "size": None if new_bytes is None else len(new_bytes),
            "binary": bool(new_bytes is not None and b"\0" in new_bytes[:8192]),
            "executable": mode == "100755",
        })
    commits = []
    try:
        log = _git(root, "log", "--format=%B%x00", f"{base}..{head}").decode(
            "utf-8", errors="replace")
        commits = [c.strip() for c in log.split("\0") if c.strip()]
    except subprocess.CalledProcessError:
        commits = []
    return changes, commits


def load_event(path=None):
    path = path or os.environ.get("GITHUB_EVENT_PATH")
    if not path or not Path(path).is_file():
        return "", ""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    pr = data.get("pull_request") or {}
    return pr.get("title") or "", pr.get("body") or ""
