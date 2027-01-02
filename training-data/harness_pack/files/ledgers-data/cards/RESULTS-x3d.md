# AnyChip card 16 — X3D placement validation (Dec 26, 2026)

Job `20261226-0913xx-anychip-x3d-placement`, exit 0. Raw:
`results-x3dplacement.json`. Placement layer:
`~/workspace/anychip-probes/x3d_placement.py` (staging — the repo
copy changes only on Cory's word).

## Verdict — PASS: the routing rule is now code, and it reproduces T5

T5's A/B was repeated *through* the placement layer: the router
picked the device, the layer pinned the process (verified live via
GetProcessAffinityMask), and the workloads ran T5's exact code.

| workload | routed to | routed | T5 hand-pinned | other CCD in-session |
|---|---|---|---|---|
| pointer chase (48 MB) | cpu_cache (LPs 0–11) | **64.9 ns/step** | 63.5 | 101.2 |
| dense GEMM (fp32 512³) | cpu_freq (LPs 12–23) | **763.7 GFLOPS** | 722.8 | 533.0 |

- Chase routed lands within 2.1% of T5's cache-CCD number and beats
  the frequency CCD by 1.56× in-session.
- GEMM routed lands +5.7% over T5's frequency-CCD number and beats
  the cache CCD in-session. (The in-session cross run, 533, came in
  below T5's 656 for the cache CCD — machine state varies between
  sessions; the routed legs are the ones that must reproduce T5,
  and both did, inside the ±15% tolerance.)
- Fallback verified: an unmeasured shape gets no route and the
  process mask is left untouched; the job restored the original
  full mask (0xFFFFFF) on exit.

The registry split is implemented as a routing table + pinning in
the staging placement layer: latency/gather shapes → `cpu_cache`,
dense GEMM → `cpu_freq`, everything else unpinned by design.

NOT CHECKED: thread-level (vs process-level) pinning for mixed
workloads in one process; placement under a loaded system (Q-tip
resident); the stdlib_dot streaming shape (T5 showed it a tie —
deliberately left unrouted).
