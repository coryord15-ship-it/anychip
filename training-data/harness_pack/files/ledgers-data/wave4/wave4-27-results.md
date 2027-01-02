# AnyChip wave 4 — #27 Picker-boundary sentinel (Dec 31, 2026)

**Verdict: RAN / ZERO DRIFT — the frozen 176-shape pickwatch panel reproduces wave 3 exactly on all three stacks; the sentinel procedure works and is cheap to re-run on any future build.** Raw: PC ~/wave4-results-g1/results.jsonl (phase p27) diffed against the wave-3 pick maps (pickwatch-results-{system,base2,pr2}-20261231-1157* on the PC).

## Result
- 176/176 shapes same_as_wave3 on stock 7.2.4, install-base2, and install-pr2.
- 33 workspace-flip shapes per stack, matching wave 3 exactly.

Zero drift is the expected same-day outcome (same builds) — the item's deliverable is the proven artifact + diff procedure: re-record the panel pick map, diff against the frozen record, and any future ROCm/Tensile update that moves a pick shows up as a named shape list instead of a silent behaviour change (which, per #48, can be a silent low-order-bits change in FP32).
