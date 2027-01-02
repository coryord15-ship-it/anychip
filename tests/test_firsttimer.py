"""First-timer entry point: flag parsing and summary files. No GPU."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import firsttimer_lib  # noqa: E402


def test_flag_defaults():
    args = firsttimer_lib.parse_args([])
    assert args.sha is None
    assert args.device is None
    assert args.no_live is False
    assert args.out is None


def test_flag_parsing_reads_every_option():
    args = firsttimer_lib.parse_args([
        "--sha", "abc123",
        "--device", "gpu0",
        "--no-live",
        "--out", "results/first-timer/demo",
    ])
    assert args.sha == "abc123"
    assert args.device == "gpu0"
    assert args.no_live is True
    assert args.out == "results/first-timer/demo"


def test_unknown_flag_exits(capsys):
    with pytest.raises(SystemExit) as exc:
        firsttimer_lib.parse_args(["--install-aiter"])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "unrecognized arguments" in err


def test_first_device_prefers_short_alias():
    inventory = {
        "devices": [
            {"stable_id": "pci-a", "aliases": ["gpu0", "gfx1201"]},
            {"stable_id": "pci-b", "aliases": ["gpu1"]},
        ]
    }
    assert firsttimer_lib.first_device_id(inventory) == "gpu0"


def test_summary_writer_records_pass_fail_and_skipped(tmp_path):
    steps = [
        {
            "name": "version",
            "cmd": "anychip --version",
            "exit": 0,
            "seconds": 0.2,
            "status": "pass",
            "note": "",
        },
        {
            "name": "pytest",
            "cmd": "pytest -q",
            "exit": 1,
            "seconds": 1.5,
            "status": "fail",
            "note": "step exited 1",
        },
        {
            "name": "runbook-run-live",
            "cmd": "anychip run --live --catalog planned --device gpu0",
            "exit": None,
            "seconds": None,
            "status": "skipped",
            "note": "--no-live skipped the RUNBOOK live sequence",
        },
    ]
    summary = firsttimer_lib.build_summary(
        sha="deadbeef",
        device="gpu0",
        started="2027-01-02T00:00:00Z",
        finished="2027-01-02T00:01:00Z",
        steps=steps,
    )
    assert summary["ok"] is False
    assert summary["sha"] == "deadbeef"
    assert summary["device"] == "gpu0"
    assert [step["status"] for step in summary["steps"]] == [
        "pass", "fail", "skipped",
    ]
    firsttimer_lib.write_summary(tmp_path, summary)
    written = json.loads((tmp_path / "summary.json").read_text(encoding="utf-8"))
    assert written["steps"][1]["exit"] == 1
    assert written["steps"][2]["status"] == "skipped"
    text = (tmp_path / "SUMMARY.md").read_text(encoding="utf-8")
    assert "SHA: deadbeef" in text
    assert "Device: gpu0" in text
    assert "pytest: fail" in text
    assert "Share SUMMARY.md and summary.json with your assistant." in text


def test_shell_entry_uses_strict_bash():
    text = (ROOT / "scripts" / "firsttimer.sh").read_text(encoding="utf-8")
    assert text.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in text
    assert "sudo" not in text
    assert "deps install" not in text
    assert "git push" not in text
