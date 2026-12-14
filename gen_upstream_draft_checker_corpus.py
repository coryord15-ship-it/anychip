#!/usr/bin/env python3
"""Generate the DRAFT upstream checker-corpus note (draft 2 of 3).

DRAFT ONLY — nothing here posts anything. The draft is generated from
TEST-RECORD.md (the five-case verification matrix, ground truth established
independently of the checker) and ships-matrix.md (checker v2 fixture matrix,
itself generated from real checker runs against fixtures) so no case, layer
result, or verdict is hand-transcribed. Regenerate after either source changes:

    python3 gen_upstream_draft_checker_corpus.py

Output: upstream-drafts/checker-corpus-note.md
Stdlib only.
"""
import pathlib
import re
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "upstream-drafts" / "checker-corpus-note.md"
RECORD = HERE / "TEST-RECORD.md"
SHIPS = HERE / "ships-matrix.md"


def parse_record_cases(text):
    rows = []
    for line in text.splitlines():
        if not line.startswith("| gfx"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 8:
            raise SystemExit(f"TEST-RECORD case row has {len(cells)} cells, expected 8 — refusing to draft")
        rows.append(cells)
    if len(rows) != 5:
        raise SystemExit(f"TEST-RECORD holds {len(rows)} cases, expected 5 — refusing to draft")
    if any(r[-1] != "yes" for r in rows):
        raise SystemExit("a TEST-RECORD case does not match ground truth — refusing to draft")
    return rows


def parse_ships_rows(text):
    rows = [ln for ln in text.splitlines() if ln.startswith("|") and "gfx" not in ln.split("|")[1]]
    # keep layer rows + verdict rows only (header/separator excluded)
    keep = []
    for ln in text.splitlines():
        if not ln.startswith("|"):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if cells[0] in ("Layer",) or set(cells[0]) <= {"-", " "}:
            continue
        if len(cells) == 6 and cells[0] not in ("Layer",):
            keep.append(ln)
    if len(keep) < 8:
        raise SystemExit(f"ships-matrix holds {len(keep)} matrix rows, expected >=8 — refusing to draft")
    return keep


def render(cases, ships_rows):
    case_table = "\n".join("| " + " | ".join(c) + " |" for c in cases)
    ships_table = ("| Layer | Group | gfx1010 | gfx1036 | gfx1201 | gfx1310 |\n"
                   "|---|---|---|---|---|---|\n" + "\n".join(ships_rows))
    return f"""# DRAFT — NOT POSTED — Cory's explicit go required before any use

**Target (when/if Cory approves):** a new issue or discussion in
ROCm/rocm-libraries offering the readiness-checker test corpus below.
No issue number is assigned in this draft — Cory chooses the venue and
wording before any use.
**Status of this document:** draft only (upstream draft 2 of 3). Found /
staged / verified states are kept separate; every table below is generated
from the verified local records, not hand-transcribed.

## What the corpus is

`gfx_target_check2.py` checks, layer by layer, whether a gfx target is
actually ready in a ROCm install + rocm-libraries tree: compiler, devlibs,
rocblas-gate, tensile-gates, and installed-rocblas (checker v2 adds
hipblaslt-tables, libraries, and firmware rows). Each layer can break
independently, and the classic failures are silent — a target can pass every
source gate and still ship no library.

The corpus is the set of cases where the correct answer was established
independently of the checker first (a from-source build, a debugger
session, a shipped production target), and the checker was then required
to reproduce that answer exactly.

## Verified cases (from TEST-RECORD.md, Dec 11, 2026, ROCm 7.2.4)

| Case | compiler | devlibs | rocblas | tensile | installed | Verdict | Matches truth |
|---|---|---|---|---|---|---|---|
{case_table}

Result stated in the record: 5/5 cases match independently established
ground truth.

## Checker v2 fixture matrix (from ships-matrix.md)

The ships matrix is fixture-based, NOT a fresh box run — it encodes the
same ground truth as local fixtures and runs the real checker against
them. It is labelled that way in its own document and in this draft.

{ships_table}

## Honest scope

- gfx1310's staging column (staging toolchain + patched tree + our
  install, READY 5/5 in the record) is a different state from stock
  gfx1310 (all layers FAIL) and the two are never merged.
- The v2-only rows (hipblaslt-tables, libraries, firmware) in the fixture
  matrix are fixture facts only, not box facts.
- No claim in this draft rests on a GPU run made for this draft; this is
  a corpus of already-verified checker answers.

## What we are offering (draft wording, for Cory to approve or edit)

The five verified cases and the fixture matrix as a reusable test corpus
for target-readiness checking, together with the checker itself, so a
missing layer for a target can be named in one run instead of found by
archaeology. Happy to adapt the corpus format to whatever the maintainers
prefer.
"""


def main():
    cases = parse_record_cases(RECORD.read_text())
    ships_rows = parse_ships_rows(SHIPS.read_text())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(cases, ships_rows))
    print(f"wrote {OUT} ({len(cases)} cases, {len(ships_rows)} ships rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
