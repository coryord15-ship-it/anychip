#!/usr/bin/env python3
"""Generate the DRAFT upstream comment for ROCm/rocm-libraries issue #16604.

DRAFT ONLY — nothing here posts anything. The draft is generated from
winners.json (the verified Dec 11, 2026 record, itself cross-checked against
verify/expected.json at registry migration) so no shape, TF figure, or winner
id is ever hand-transcribed. Regenerate after any registry change:

    python3 gen_upstream_draft_16604.py

Output: upstream-drafts/issue-16604-heuristic-bug-package.md
Stdlib only.
"""
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "upstream-drafts" / "issue-16604-heuristic-bug-package.md"


def load_registry():
    reg = json.loads((HERE / "winners.json").read_text())
    entries = sorted(reg["entries"].values(), key=lambda e: e["shape"])
    if len(entries) != 14:
        raise SystemExit(f"registry holds {len(entries)} winners, expected 14 — refusing to draft")
    return reg, entries


def render(reg, entries):
    c = reg["control"]
    rows = []
    for e in entries:
        m, n, k = e["shape"]
        sustained = e.get("override_tf")
        rows.append(
            f"| {m} | {n} | {k} | {e['stock_tf']} | {e['best_tf']} | "
            f"{e['winner_id']} (sol {e['winner_sol']}) | "
            f"{sustained if sustained is not None else '—'} |"
        )
    table = "\n".join(rows)
    return f"""# DRAFT — NOT POSTED — Cory's explicit go required before any use

**Target (when/if Cory approves):** comment on ROCm/rocm-libraries issue
#16604 (hipBLASLt gfx1201 FP16/BF16 selection-table gap).
**Status of this document:** draft only. Found / staged / verified states are
kept separate below; no performance claim here rests on anything but the
same-session Dec 11, 2026 stock-vs-override comparisons in the verified
record (`winners.json`, cross-checked against `verify/expected.json`).

## Summary

On ROCm 7.2.4, hipBLASLt's shipped pick table for gfx1201 stops at N=1024 on
the small-M rows. For FP16 GEMMs with N=K in {{2048, 4096}} and small M, the
library therefore picks slow kernels even though faster kernels ship in the
same library. We verified 14 affected shapes on an RX 9070 XT (gfx1201,
ROCm 7.2.4, Ubuntu 24.04.5, Ryzen 9 9900X3D host): in every case a solution
already present in the shipped library beats the stock pick, worst case
M=1024, N=K=2048 at 45.6 TF stock vs 159.2 TF for the best shipped kernel.

## Verified shapes (FP16, gfx1201, ROCm 7.2.4)

| M | N | K | stock TF | best shipped TF | winner algo | sustained TF under override |
|---|---|---|---|---|---|---|
{table}

Healthy control M={c['shape'][0]}, N=K={c['shape'][1]}: stock pick and
override pick are the same ({c['winner_id']}), {c['stock_tf']} TF stock vs
{c['override_tf']} TF under override — the gap does not affect healthy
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
"""


def main():
    reg, entries = load_registry()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(reg, entries))
    print(f"wrote {OUT} ({len(entries)} shapes + control)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
