# DRAFT — NOT POSTED — Cory's explicit go required before any use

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
| gfx1310, stock 7.2.4 + pristine tree | FAIL | FAIL | FAIL | FAIL | FAIL | NOT READY (all) | yes |
| gfx1310, staging root + patched tree + our install | PASS | PASS | PASS | PASS | PASS | READY 5/5 | yes |
| gfx1201, stock | PASS | PASS | PASS | PASS | PASS | READY 5/5 | yes |
| gfx1010, stock | PASS | PASS | PASS | PASS | FAIL | NOT READY — installed | yes |
| gfx1036, stock | PASS | PASS | FAIL | PASS | FAIL | NOT READY — rocblas, installed | yes |

Result stated in the record: 5/5 cases match independently established
ground truth.

## Checker v2 fixture matrix (from ships-matrix.md)

The ships matrix is fixture-based, NOT a fresh box run — it encodes the
same ground truth as local fixtures and runs the real checker against
them. It is labelled that way in its own document and in this draft.

| Layer | Group | gfx1010 | gfx1036 | gfx1201 | gfx1310 |
|---|---|---|---|---|---|
| compiler | build | PASS | PASS | PASS | FAIL |
| devlibs | build | PASS | PASS | PASS | FAIL |
| rocblas-gate | build | PASS | FAIL | PASS | FAIL |
| tensile-gates | build | PASS | PASS | PASS | FAIL |
| installed-rocblas | ship | FAIL | FAIL | PASS | FAIL |
| hipblaslt-tables | ship | FAIL | FAIL | PASS | FAIL |
| libraries | ship | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN |
| firmware | ship | UNKNOWN | UNKNOWN | UNKNOWN | UNKNOWN |
| **build/ship verdict** | — | not-ready | not-ready | build/ship ready | not-ready |
| **runtime** | — | not-run | not-run | not-run | not-run |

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
