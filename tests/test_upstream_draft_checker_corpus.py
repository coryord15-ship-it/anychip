#!/usr/bin/env python3
"""Tests for the checker-corpus upstream draft (draft 2 of 3): generated
from TEST-RECORD.md + ships-matrix.md, every case exact, clearly a draft."""
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DRAFT = ROOT / "upstream-drafts" / "checker-corpus-note.md"

fails = []
def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


def test_upstream_draft_checker_corpus_end_to_end():
    r = subprocess.run([sys.executable, str(ROOT / "gen_upstream_draft_checker_corpus.py")],
                       capture_output=True, text=True)
    check("generator runs", r.returncode == 0)
    check("draft exists", DRAFT.exists())
    text = DRAFT.read_text() if DRAFT.exists() else ""

    check("marked DRAFT / NOT POSTED", "DRAFT — NOT POSTED" in text)
    check("requires Cory's go", "Cory's explicit go required" in text)
    check("draft 2 of 3 labelled", "upstream draft 2 of 3" in text)
    check("no invented issue number", "No issue number is assigned" in text)
    check("5/5 result stated", "5/5 cases match" in text)
    check("staging not merged caveat", "never merged" in text)
    check("fixture not box-run caveat", "fixture-based, NOT a fresh box run" in text)

    record = (ROOT / "TEST-RECORD.md").read_text()
    for line in record.splitlines():
        if line.startswith("| gfx"):
            check(f"case row exact: {line.split('|')[1].strip()}", line in text)

    ships = (ROOT / "ships-matrix.md").read_text()
    ships_rows = []
    for line in ships.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 6 and cells[0] not in ("Layer",) and set(cells[0]) - {"-"}:
            ships_rows.append(line)
    check("ships source has >=8 rows", len(ships_rows) >= 8)
    for line in ships_rows:
        check(f"ships row exact: {line.split('|')[1].strip()}", line in text)

    print(f"\n{len(fails)} failures")
    assert not fails, f"{len(fails)} check(s) failed: {fails}"


if __name__ == "__main__":
    try:
        test_upstream_draft_checker_corpus_end_to_end()
    except AssertionError as e:
        print(e)
        sys.exit(1)
    sys.exit(0)
