"""Read commands must not rewrite tracked files."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _status():
    proc = subprocess.run(
        ["git", "status", "--porcelain"],
        cwd=str(ROOT), capture_output=True, text=True, check=True)
    return proc.stdout


def test_read_commands_leave_git_status_clean():
    before = _status()
    commands = [
        ["report", "gfx1201"],
        ["gaps", "gfx1201"],
        ["dtype-matrix", "stats"],
        ["questions", "stats"],
        ["--help"],
    ]
    for args in commands:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "anychip_cli.py"), *args],
            cwd=str(ROOT), capture_output=True, text=True)
        assert proc.returncode == 0, proc.stderr + proc.stdout
    assert _status() == before
    assert "reports/gaps-rx-9070-xt.json" not in _status()
