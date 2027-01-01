# F2 — NN gap map / coverage census: results (Dec 31, 2026)

320/320 cells executed, 0 init errors. Raw records: PC
`~/fp8-hammer/results/f2.jsonl`. Per cell: heuristic candidate count,
first-pick solution index, first-pick workspace demand, and a run of the
first candidate.

## Verdict: the NN *existence* gap is dead on this grid

**Every one of the 320 cells — all four orientations, both FP8 formats —
returns heuristic candidates, and every first pick runs.** There is no
empty NN cell, no orientation with zero solutions, no first-pick run
failure anywhere in the census grid (40 shapes incl. K ∈ {1,2,4,8,24,40,
100,1000,4104}, M/N ∈ {1,3,7,15}, 33³, 1023³, 2049³).

Candidate counts (mean of 40 per fmt × orientation; e4m3 and e5m2
identical in structure): TN 16.0 (full set in all 40 cells), NN 14.7,
TT 13.9, NT 13.3. The thin cells (4–6 candidates) are the tiny and
odd shapes — 4×4 long-K (6), M ∈ {1,3} rows at K=4096 (4), M=7 (6) —
and they are thin in *every* orientation, not NN-specific. 100/320 first
picks demand workspace (64 KiB–512 KiB where nonzero).

## What this does to the planned GitHub draft

The draft premise inherited from the wave-3 census — "no fast FP8
kernel in NN orientation" — **cannot be posted as an absence claim.**
The census evidence says NN FP8 exists and runs everywhere probed. What
survives as postable material is a *performance* statement, and it has
to be built from F1/F5 numbers, not from this census: in F1, NN's worst
pick is 2.02× and its mean is mid-pack (TT is worse); the 210 TF wave-3
census figure came through the framework route at a TN-shaped problem.
If a draft goes out, its honest claim is the narrow one: FP8 NN pick
quality and peak rates trail TN on gfx1201 — with the F1/F5 tables as
the evidence. The absence framing is hereby retired, by measurement.
