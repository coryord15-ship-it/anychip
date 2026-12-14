#!/usr/bin/env python3
"""Tests for the PR #17721 follow-up draft (draft 3 of 3): generated from
upstream.lock.json + TEST-RECORD.md, clearly a draft, bot status honest."""
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DRAFT = ROOT / "upstream-drafts" / "pr-17721-followup-note.md"

fails = []
def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


def test_upstream_draft_pr17721_end_to_end():
    r = subprocess.run([sys.executable, str(ROOT / "gen_upstream_draft_pr17721.py")],
                       capture_output=True, text=True)
    check("generator runs", r.returncode == 0)
    check("draft exists", DRAFT.exists())
    text = DRAFT.read_text() if DRAFT.exists() else ""

    check("marked DRAFT / NOT POSTED", "DRAFT — NOT POSTED" in text)
    check("requires Cory's go", "Cory's explicit go required" in text)
    check("draft 3 of 3 labelled", "upstream draft 3 of 3" in text)
    check("PR URL exact", "https://github.com/ROCm/rocm-libraries/pull/17721" in text)
    check("PR title exact", "rocBLAS: reference enablement for gfx1310 (RDNA 5) - build-verified only" in text)
    check("tracking issue URL exact", "https://github.com/ROCm/rocm-libraries/issues/17722" in text)
    check("build-verified only stated", "build-verified" in text)
    check("no silicon stated", "No\n  gfx1310 silicon exists" in text or "no silicon" in text.lower())
    check("bot re-scan NOT claimed passed", "does NOT claim the description check has passed" in text)
    check("bot re-scan pending stated", "re-scan" in text and "pending" in text)
    check("unit-test warning acknowledged", "warning-only" in text)
    check("staging vs stock never merged", "never merged" in text)
    check("stale-draft caveat", "must be regenerated/re-checked" in text)

    lock = json.loads((ROOT / "upstream.lock.json").read_text())
    trees = lock["source_trees"]
    check("head commit from lockfile", trees["fork-branch-gfx1310-rocblas"]["commit"] in text)
    check("base commit from lockfile", trees["rocm-libraries-fork-develop-base"]["commit"] in text)
    check("staging commit from lockfile", trees["staging-llvm"]["commit"] in text)
    check("ROCm version from lockfile", lock["rocm"]["version"] in text)

    record = (ROOT / "TEST-RECORD.md").read_text()
    for line in record.splitlines():
        if line.startswith("| gfx1310"):
            check(f"gfx1310 row exact: {line.split('|')[1].strip()}", line in text)

    print(f"\n{len(fails)} failures")
    assert not fails, f"{len(fails)} check(s) failed: {fails}"


if __name__ == "__main__":
    try:
        test_upstream_draft_pr17721_end_to_end()
    except AssertionError as e:
        print(e)
        sys.exit(1)
    sys.exit(0)
