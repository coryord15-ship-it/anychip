# gfx_target_check.py — Test Record

Run: Dec 11, 2026, on the Linux box (Ubuntu 24.04.5, ROCm 7.2.4 stock +
staging toolchain built for the gfx1310 work). Script installed at
~/tools/gfx-target-check/gfx_target_check.py; raw output saved on the box at
~/tools/gfx-target-check/test-record-20261211.txt.

Ground truth was established independently of the checker: the gfx1310 staging
column is the toolchain + tree that actually compiled and installed rocBLAS
for gfx1310 (PR #17721); the gfx1010 installed-layer failure is the wall that
forced the Dec 10 from-source rocBLAS build; the gfx1036 rocBLAS failure is
the debugger's Dec 11 finding (no Tensile library for gfx1036 in stock
rocBLAS); gfx1201 is a shipped production target.

| Case | compiler | devlibs | rocblas | tensile | installed | Verdict | Matches truth |
|---|---|---|---|---|---|---|---|
| gfx1310, stock 7.2.4 + pristine tree | FAIL | FAIL | FAIL | FAIL | FAIL | NOT READY (all) | yes |
| gfx1310, staging root + patched tree + our install | PASS | PASS | PASS | PASS | PASS | READY 5/5 | yes |
| gfx1201, stock | PASS | PASS | PASS | PASS | PASS | READY 5/5 | yes |
| gfx1010, stock | PASS | PASS | PASS | PASS | FAIL | NOT READY — installed | yes |
| gfx1036, stock | PASS | PASS | FAIL | PASS | FAIL | NOT READY — rocblas, installed | yes |

Notable: gfx1036's device bitcode (oclc_isa_version_1036.bc) and Tensile
entries exist in stock 7.2.4 — its blockers are only the rocBLAS target gate
and the missing shipped library, exactly as the debugger found.

Result: 5/5 cases match independently established ground truth.
