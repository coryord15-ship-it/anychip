# DRAFT — NOT POSTED — Cory's explicit go required before any use

**Target (when/if Cory approves):** comment on ROCm/rocm-libraries issue
#16604 (hipBLASLt gfx1201 FP16/BF16 selection-table gap).
**Status of this document:** draft only. Found / staged / verified states are
kept separate below; no performance claim here rests on anything but the
same-session Dec 11, 2026 stock-vs-override comparisons in the verified
record (`winners.json`, cross-checked against `verify/expected.json`).

## Summary

On ROCm 7.2.4, hipBLASLt's shipped pick table for gfx1201 stops at N=1024 on
the small-M rows. For FP16 GEMMs with N=K in {2048, 4096} and small M, the
library therefore picks slow kernels even though faster kernels ship in the
same library. We verified 14 affected shapes on an RX 9070 XT (gfx1201,
ROCm 7.2.4, Ubuntu 24.04.5, Ryzen 9 9900X3D host): in every case a solution
already present in the shipped library beats the stock pick, worst case
M=1024, N=K=2048 at 45.6 TF stock vs 159.2 TF for the best shipped kernel.

## Verified shapes (FP16, gfx1201, ROCm 7.2.4)

| M | N | K | stock TF | best shipped TF | winner algo | sustained TF under override |
|---|---|---|---|---|---|---|
| 128 | 2048 | 2048 | 33.4 | 50.8 | 5c540100 (sol 87132) | — |
| 128 | 4096 | 4096 | 83.7 | 125.4 | e24f0100 (sol 85986) | — |
| 256 | 2048 | 2048 | 72.1 | 105.7 | 9c4f0100 (sol 85916) | — |
| 256 | 4096 | 4096 | 84.0 | 164.3 | a04f0100 (sol 85920) | — |
| 512 | 2048 | 2048 | 108.4 | 150.7 | a04f0100 (sol 85920) | — |
| 640 | 2048 | 2048 | 73.0 | 123.0 | cf4f0100 (sol 85967) | 115.28 |
| 640 | 4096 | 4096 | 83.4 | 154.5 | e54f0100 (sol 85989) | — |
| 768 | 2048 | 2048 | 85.0 | 144.1 | d84f0100 (sol 85976) | — |
| 768 | 4096 | 4096 | 89.5 | 171.6 | f74f0100 (sol 86007) | — |
| 896 | 2048 | 2048 | 85.7 | 140.5 | a04f0100 (sol 85920) | 130.34 |
| 896 | 4096 | 4096 | 88.0 | 154.0 | f74f0100 (sol 86007) | — |
| 1024 | 2048 | 2048 | 45.6 | 159.2 | a04f0100 (sol 85920) | 150.5 |
| 1024 | 4096 | 4096 | 83.5 | 163.6 | fa4f0100 (sol 86010) | 168.4 |
| 3712 | 2048 | 2048 | 70.3 | 150.7 | f74f0100 (sol 86007) | 145.0 |

Healthy control M=2048, N=K=4096: stock pick and
override pick are the same (9e4f0100), 157.0 TF stock vs
157.06 TF under override — the gap does not affect healthy
shapes, and a corrected table need not touch them.

## Notes / honest scope

- 128@2048: the override pick is the sweep winner, but its warm speed is a
  wash vs stock — smallest shape in the set, no regression either way. Its
  evidence is the pick, not the speed.
- The local workaround side-loads corrected tables via
  `HIPBLASLT_TENSILE_LIBPATH` (the documented hook); no stock files are
  modified. A table entry must not point at a solution in a different `.dat`
  file — that segfaults libhipblaslt on load — so the 128@2048 entry lives
  in its home (no-bias) file; the other 13 entries were added to the bias
  file (4,612 → 4,625 entries; no-bias file 25 → 26).
- PyTorch does not benefit from this workaround as built: torch reaches the
  library transposed and is governed by a different table file. Same
  disease, second file — reported here so the fix is not assumed to be
  one table only.
- As of Dec 11, 2026, the upstream fix referenced on the issue (PR #16497,
  then #16616) was still unmerged. This draft should be re-checked against
  the issue before any use, and dropped if a released ROCm already ships
  the corrected tables.

## What we are asking (draft wording, for Cory to approve or edit)

That the selection tables for gfx1201 be extended past N=1024 on the
small-M rows for these shapes, or that the heuristic fall back to the best
shipped solution instead of the slow default when the table has no entry.
Benchmark data for all 14 shapes above is available from the verified
record on request.
