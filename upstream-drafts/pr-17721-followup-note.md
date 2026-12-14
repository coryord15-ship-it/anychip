# DRAFT — NOT POSTED — Cory's explicit go required before any use

**Target (when/if Cory approves):** a follow-up comment/update on the
already-open ROCm/rocm-libraries PR #17721 — "rocBLAS: reference enablement for gfx1310 (RDNA 5) - build-verified only"
(https://github.com/ROCm/rocm-libraries/pull/17721). This draft posts nothing and edits nothing by itself.
**Status of this document:** draft only (upstream draft 3 of 3). Found /
staged / verified states are kept separate; commits and checker rows below
are generated from the verified local records (upstream.lock.json,
TEST-RECORD.md), not hand-transcribed. PR metadata was verified Dec 11,
2026 via the GitHub connector and must be re-checked live before any use.

## Draft wording (for Cory to approve or edit)

Follow-up note on PR #17721 (fork branch `gfx1310-rocblas`, 11
commits, 45 files changed, head `c804f505` on develop base
`68a0b468`):

- **Scope, unchanged:** this is a build-verified reference enablement
  only. rocBLAS for gfx1310 was built and installed with the ROCm staging
  LLVM (amd-staging `b67459e7`, clang 24) plus
  the stock ROCm 7.2.4 runtime, side-installed to
  `~/rocblas-gfx1310-install` with the stock install untouched. No
  gfx1310 silicon exists, so nothing here is a runtime claim.
- **Tracking issue:** #17722 (https://github.com/ROCm/rocm-libraries/issues/17722) was
  created and "ISSUE ID: https://github.com/ROCm/rocm-libraries/issues/17722" was added as the first line of the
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
| gfx1310, stock 7.2.4 + pristine tree | FAIL | FAIL | FAIL | FAIL | FAIL | NOT READY (all) | yes |
| gfx1310, staging root + patched tree + our install | PASS | PASS | PASS | PASS | PASS | READY 5/5 | yes |

Happy to adjust the change set or add a test file in whatever form the
maintainers prefer.

## Honest scope

- Build-verified only: full build + install verified, the install tree
  holds the gfx1310 hsaco; no silicon, no runtime numbers, none implied.
- Bot re-scan pending is stated as pending, never as passed.
- If the PR's live state has moved since Dec 11, 2026 (labels, reviews,
  bot results), this draft is stale and must be regenerated/re-checked
  before any use.
