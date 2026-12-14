#!/usr/bin/env python3
"""Tests for the #16604 upstream draft: it must be generated from the
verified registry, carry every shape exactly, and stay clearly a draft."""
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
DRAFT = ROOT / "upstream-drafts" / "issue-16604-heuristic-bug-package.md"

fails = []
def check(name, cond):
    print(("PASS " if cond else "FAIL ") + name)
    if not cond:
        fails.append(name)


def test_upstream_drafts_end_to_end():
    # regenerate from source so the draft can never drift from winners.json
    r = subprocess.run([sys.executable, str(ROOT / "gen_upstream_draft_16604.py")],
                       capture_output=True, text=True)
    check("generator runs", r.returncode == 0)
    check("draft exists", DRAFT.exists())
    text = DRAFT.read_text() if DRAFT.exists() else ""

    check("marked DRAFT / NOT POSTED", "DRAFT — NOT POSTED" in text)
    check("requires Cory's go", "Cory's explicit go required" in text)
    check("names issue 16604", "#16604" in text)
    check("notes upstream fix unmerged (Dec 11)", "still unmerged" in text and "#16497" in text and "#16616" in text)
    check("no merged/accepted claim for the fix", "fix is merged" not in text and "fix was merged" not in text)

    reg = json.loads((ROOT / "winners.json").read_text())
    entries = sorted(reg["entries"].values(), key=lambda e: e["shape"])
    check("registry has 14 winners", len(entries) == 14)
    for e in entries:
        m, n, k = e["shape"]
        row = f"| {m} | {n} | {k} | {e['stock_tf']} | {e['best_tf']} | {e['winner_id']} (sol {e['winner_sol']}) |"
        check(f"shape {m}x{n}x{k} row exact", row in text)
    c = reg["control"]
    check("control present exact",
          f"M={c['shape'][0]}, N=K={c['shape'][1]}" in text and c["winner_id"] in text
          and str(c["stock_tf"]) in text and str(c["override_tf"]) in text)
    check("torch scope caveat present", "PyTorch does not benefit" in text)
    check("cross-file segfault caveat present", "segfaults libhipblaslt on load" in text)

    print(f"\n{len(fails)} failures")
    assert not fails, f"{len(fails)} check(s) failed: {fails}"


if __name__ == "__main__":
    try:
        test_upstream_drafts_end_to_end()
    except AssertionError as e:
        print(e)
        sys.exit(1)
    sys.exit(0)
