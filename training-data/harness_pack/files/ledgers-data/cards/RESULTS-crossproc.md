# AnyChip Card 8 — Cross-processor split matrix (paper test T4)

Job: `anychip-crossproc-split-matrix`, done, exit 0. Full data:
`results-crossproc.json`. Task: batched fp32 dot, rows=1024, k=4096,
reps=2 (8.39M elements), row-split across every subset of
{CPU, 9070 XT, 5700 XT, iGPU} — 15 legs, all sinks verified against
the fp64 anchor (rel err ≤ 2.5e-07 everywhere). The Qwen4 decode
slice in T4's design was not run: it needs a loaded model server and
LM Studio stays untouched.

## The joint ledger (the point of the test)

| member | compute-only | distribution (stage 16 MB) | gather |
|---|---|---|---|
| CPU (numpy) | 1.8 Gelem/s | — | — |
| 9070 XT | 54.5 Gelem/s | 6.45 ms | 0.03 ms |
| 5700 XT | 30.9 Gelem/s | 6.38 ms | 0.02 ms |
| iGPU | 11.2 Gelem/s | 7.25 ms | 0.01 ms |

## Effective rates with joints charged (concurrent model)

Singles: CPU 1.75, 9070 1.26, 5700 1.26, iGPU 1.05 Gelem/s.
Best pair: CPU+5700 1.42. Full set: 0.98. **No split beats the best
single member; every added GPU member makes the leg slower**, because
each charges ~6.5 ms of staging against ~0.2–0.7 ms of compute.

## Verdict

At this task size the split question is not close: distribution joints
cost 10–40× the compute they enable. T4's design question — "for which
workloads, at which sizes, does sharing pay after the joints are
charged?" — gets its first measured boundary: **not at 16 MB /
8.4M-element scale with per-run staging.** Splits can only pay when
weights are already resident on the members (the staging paid once,
amortized over many runs) or when the task is far larger. That is a
residency argument, not a sharing argument — it strengthens the
paper's H2/H3 framing (a second card as a *resident pool*) and retires
any "split one small job across everything" idea with numbers, not
vibes. The combined-device profiles stay what the paper called them:
a warning, now with a price list attached.
