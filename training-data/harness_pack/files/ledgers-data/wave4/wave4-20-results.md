# AnyChip wave 4 — #20 Launch-overhead census (Dec 31, 2026)

**Verdict: RAN — the many-small-ops wall is priced: a queued hipBLASLt GEMM launch costs 7–9.3 µs of CPU per launch, a trivial kernel 1.8–2.6 µs, and any pattern that syncs per op pays 22–32 µs per op.** Raw: PC ~/wave4-results-g2b/results.jsonl (torch 2.11, RX 9070 XT).

| Op | Enqueue µs/launch (N=100) | Enqueue µs (N=10000) | Sync-per-op µs |
|---|---|---|---|
| add_ (1 element) | 1.98 | 1.79 | 22.4 |
| mm 1×1 (via hipBLASLt) | 9.12 | 9.32 | 32.0 |
| mm 16×1×3 | 7.00 | 7.03 | 28.1 |

- Queue depth: 100,000 queued add_ launches keep enqueue at 2.57 µs — the CPU can run far ahead; the queue does not throttle at 100k depth (backlog drain 48 ms after the enqueue loop).
- Ceilings that follow: ~110–140k hipBLASLt launches/s CPU-bound if perfectly queued; ~500k trivial launches/s; but only ~31–45k ops/s for any loop that synchronizes per op.

## Why this is in the queue
A SYOPHYTE-style many-small-ops design (or any per-layer/per-expert dispatch loop) lives or dies on these numbers: batching is worth ~4× over per-op sync before any kernel time is counted, and hipBLASLt's per-call CPU cost (~7–9 µs) — not GPU time — is the floor for small-GEMM dispatch on this stack.
