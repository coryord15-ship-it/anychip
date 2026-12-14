#!/usr/bin/env python3
"""Generate the DRAFT follow-up note for ROCm/rocm-libraries PR #17721.

DRAFT ONLY — nothing here posts or edits anything. PR #17721 is already
open; this draft is wording for a possible follow-up comment/update on it,
for Cory to approve or edit first.

Generated from verified local records so no commit, version, or checker
result is hand-transcribed:
  - upstream.lock.json (PR head c804f505, develop base 68a0b468, staging
    LLVM b67459e7 / clang 24, ROCm 7.2.4, gfx1310 side install)
  - TEST-RECORD.md (the two gfx1310 checker rows, byte-exact)
PR metadata (number/title/commits/files, tracking issue #17722, bot-flag
status) is stated as recorded Dec 11, 2026 and verified then via the
GitHub connector; it must be re-checked live before any use.

    python3 gen_upstream_draft_pr17721.py

Output: upstream-drafts/pr-17721-followup-note.md
Stdlib only.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "upstream-drafts" / "pr-17721-followup-note.md"
LOCK = HERE / "upstream.lock.json"
RECORD = HERE / "TEST-RECORD.md"

PR_URL = "https://github.com/ROCm/rocm-libraries/pull/17721"
PR_TITLE = "rocBLAS: reference enablement for gfx1310 (RDNA 5) - build-verified only"
ISSUE_URL = "https://github.com/ROCm/rocm-libraries/issues/17722"
PR_COMMITS = 11
PR_FILES = 45


def load_sources():
    lock = json.loads(LOCK.read_text())
    trees = lock["source_trees"]
    head = trees["fork-branch-gfx1310-rocblas"]["commit"]
    base = trees["rocm-libraries-fork-develop-base"]["commit"]
    staging = trees["staging-llvm"]
    if trees["fork-branch-gfx1310-rocblas"].get("note") != "PR #17721 head":
        raise SystemExit("lockfile gfx1310 branch is not labelled PR #17721 head — refusing to draft")
    rows = [ln for ln in RECORD.read_text().splitlines() if ln.startswith("| gfx1310")]
    if len(rows) != 2:
        raise SystemExit(f"TEST-RECORD holds {len(rows)} gfx1310 rows, expected 2 — refusing to draft")
    if any(r.rstrip().endswith("| yes |") is False for r in rows):
        raise SystemExit("a gfx1310 TEST-RECORD row does not match ground truth — refusing to draft")
    return lock, head, base, staging, rows


def render(lock, head, base, staging, rows):
    case_table = "\n".join(rows)
    return f"""# DRAFT — NOT POSTED — Cory's explicit go required before any use

**Target (when/if Cory approves):** a follow-up comment/update on the
already-open ROCm/rocm-libraries PR #17721 — "{PR_TITLE}"
({PR_URL}). This draft posts nothing and edits nothing by itself.
**Status of this document:** draft only (upstream draft 3 of 3). Found /
staged / verified states are kept separate; commits and checker rows below
are generated from the verified local records (upstream.lock.json,
TEST-RECORD.md), not hand-transcribed. PR metadata was verified Dec 11,
2026 via the GitHub connector and must be re-checked live before any use.

## Draft wording (for Cory to approve or edit)

Follow-up note on PR #17721 (fork branch `gfx1310-rocblas`, {PR_COMMITS}
commits, {PR_FILES} files changed, head `{head}` on develop base
`{base}`):

- **Scope, unchanged:** this is a build-verified reference enablement
  only. rocBLAS for gfx1310 was built and installed with the ROCm staging
  LLVM (amd-staging `{staging['commit']}`, clang {staging['clang']}) plus
  the stock ROCm {lock['rocm']['version']} runtime, side-installed to
  `~/rocblas-gfx1310-install` with the stock install untouched. No
  gfx1310 silicon exists, so nothing here is a runtime claim.
- **Tracking issue:** #{ISSUE_URL.rsplit('/', 1)[-1]} ({ISSUE_URL}) was
  created and "ISSUE ID: {ISSUE_URL}" was added as the first line of the
  PR description on Dec 11, 2026 (verified via the connector at the
  time). The PR bot's re-scan after that edit was still pending at last
  check — this note does NOT claim the description check has passed.
- **Unit-test warning:** the bot's warning that Tensile .py changes
  (AsmCaps.py, Common.py) ship with no accompanying test file remains
  warning-only; it is acknowledged here, not argued away.
- **Readiness checker, staging vs stock:** the layer-by-layer checker
  built from this work reproduces the two gfx1310 states exactly, and
  the two are never merged:

| Case | compiler | devlibs | rocblas | tensile | installed | Verdict | Matches truth |
|---|---|---|---|---|---|---|---|
{case_table}

Happy to adjust the change set or add a test file in whatever form the
maintainers prefer.

## Honest scope

- Build-verified only: full build + install verified, the install tree
  holds the gfx1310 hsaco; no silicon, no runtime numbers, none implied.
- Bot re-scan pending is stated as pending, never as passed.
- If the PR's live state has moved since Dec 11, 2026 (labels, reviews,
  bot results), this draft is stale and must be regenerated/re-checked
  before any use.
"""


def main():
    lock, head, base, staging, rows = load_sources()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(lock, head, base, staging, rows))
    print(f"wrote {OUT} (head {head}, {len(rows)} gfx1310 rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
