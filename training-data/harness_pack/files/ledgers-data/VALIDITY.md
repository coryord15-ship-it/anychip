# AnyChip Suite — Measurement-Validity Procedure (Layer 0 gate)

**Status:** established Jan 1, 2027, battery session 1. This gate runs
*before* the substrate census and binds every timed or pooled number the
battery produces (GRID-RULES.md §6). A number that did not pass through
this procedure is a draft, not a result.

**Boundary (this writing):** RX 9070 XT (gfx1201), ROCm 7.2.4, torch
2.11.0+rocm7.2 (~/torch211-venv), Linux, Jan 1, 2027. Raw evidence:
PC ~/battery-out/s1_recon.json, s1_census_torch.json.

---

## 1. Clock policy

- Pin performance level to `high` (`sudo rocm-smi --setperflevel=high`)
  for timed runs where the stack allows it — on this box the job user
  has non-interactive sudo (verified Jan 1) and pin/unpin both succeed.
  Restore `auto` at the end of every job that pins. The perflevel in
  force is a boundary field on every timed result.
- Log sclk / mclk / package power / junction temperature with every
  timed run (start + end snapshots minimum; 1 Hz sampling for sustained
  arms). A timed result without its clock log is incomplete.
- **Power is data-dependent; throughput is not** (measured Jan 1,
  2027, battery session 1): at identical GEMM speed and clocks,
  zeros-filled inputs drew ~40% less power than random/real data
  (BF16 155 W vs 259 W; FP8 208 W vs 372 W). Power legs use
  non-degenerate data; a power figure measured on zeros is labelled
  as such or not reported.
- If pinning is ever refused, runs proceed at `auto` with the refusal
  recorded — never silently.

## 2. Timer discipline (measured Jan 1, 2027)

- Host `perf_counter_ns` granularity: ~80–90 ns (min positive delta
  80 ns, median 90 ns over 2,000 samples). Fine for job-level timing.
- CUDA-event timing: kernel-time values sit on a ~0.1 µs lattice, BUT
  an empty event pair (record/record, nothing between) reads a minimum
  positive delta of **≈5.2 µs**. Consequence, binding on all battery
  timing: **a single event pair cannot resolve anything under ~5 µs** —
  sub-5 µs work is timed by repetition loops (N iterations inside one
  event pair, divided), never by single pairs. Kernel times in the
  5–50 µs band carry the floor as a stated uncertainty.
- Median-of-N (N ≥ 5) for every reported time; the spread is recorded
  when it exceeds 5% of the median.

## 3. First-call rules (from WHY-phase W5 / W27 / W28)

- One throwaway call after process start absorbs the in-process
  first-call premium (library load + handle init, ~235 ms total in W5)
  before any timing.
- Touch every stream once before timing on it (W27: the ~5 ms
  fresh-stream toll is a host launch-path first-touch cost).
- One throwaway GEMM after any OOM before trusting timings again
  (W28: allocator drain + re-establishment spike).

## 4. Reservoir-sanity rule (the #1655 rule)

Born from the WHY session-2 catch: a single garbage reservoir entry
(max 2.679e36) carried **100% of a pooled metric's energy**, and the
pooled number was meaningless until the entry was excluded. Binding
procedure for every pooled statistic over a sampled reservoir (energy
shares, mean-of-squares, amax pools, error aggregates):

1. **Finiteness scan first.** Count non-finite entries; quarantine them
   and report the count beside the metric. A pooled metric over a
   reservoir with unreported non-finites is void.
2. **Dominance check.** Compute the largest single entry's share of
   the pooled quantity. If one entry carries >50% of the pooled
   energy — or max|entry| exceeds the reservoir's median|entry| by
   more than 6 orders of magnitude — the entry is quarantined, the
   quarantine is reported alongside the metric, and if the quarantine
   changes any verdict the metric is published both ways.
3. **Top-share travels with the number.** Every pooled figure the
   battery publishes carries its top-contributor share. A pooled
   number without it is incomplete, the same as a timed number
   without its clock log.

## 5. Sentinel + expiry discipline

- The repo sentinel set (anychip repo, campaigns/SENTINEL-SET.md,
  S1–S9) re-runs on every ROCm / library / driver change; a sentinel
  miss marks every verdict stamped with the old stack as stale until
  re-graded.
- Any census verdict naming an installed/absent component expires
  when the stack version changes (the #268 stale-premise lesson:
  "headers not installed" stayed on the books after it stopped being
  true).

## 6. Grade-the-grader (anchor verification, Jan 1, 2027)

The FP64 anchor every error grade rests on was itself graded against
double-double arithmetic (Dekker splitting; the dd reference is exact
on an integer-valued self-check). Long-K spot checks (M=N=64,
K=65,536), PC ~/battery-out/s1_grade_grader.json:

- Random-normal: FP64 GPU GEMM vs dd — max abs err 1.6e-11 on
  results to ~1.0e3; RMS relative err 7.8e-13; rerun bitwise
  identical.
- Adversarial cancellation (term/result ratio 5.4e9): error is
  2.7e-16 relative to Σ|terms| — ≈1.2 ulps of the *term scale*. The
  anchor's error scales with the terms, not the result: it does not
  hide error inside cancellation.
- K-split spread (two half-GEMMs summed) is 1.8e-11, the same size
  as the full GEMM's own dd error — accumulation-order variation is
  inside the anchor's stated error, not additional to it.

**Verdict: the anchor is sound, with ~8 orders of magnitude of
headroom** under the finest grade it will ever anchor (1e-4). Error
grades in this battery may treat the FP64 reference as exact, with
the two named caveats: quote errors relative to Σ|terms| (or the
input scale) in cancellation-heavy cells, and remember the anchor's
own floor is ~1e-11 absolute at K=65,536 scale.

---

## CORRECTION — clock sampling path (appended Jan 1, 2027, settlement session)

Session 1's clock logs sampled
`/sys/class/drm/card3/device/hwmon/hwmon9/freq1_input`. On this
box, **card3 (PCI 0000:7f:00.0) is the iGPU, not the RX 9070 XT**:
card1 (PCI 0000:03:00.0, hwmon7) is the 9070 XT; card2 (PCI
0000:07:00.0, hwmon8) is the 5700 XT. The "sclk 2,200 MHz flat"
readings in session 1's records are the iGPU's clock (its maximum,
held there by the global perflevel pin). Sampled on its own path
during identical loads, the 9070 XT runs at sclk median ~2,516 MHz
(pinned high). Binding amendment to §1: **a clock log must name
the device by PCI endpoint and the sampler must resolve the card
from that endpoint** (the endpoint is the LAST PCI address in the
hwmon path's realpath — the first address is an upstream root
port). Card indices are not stable identifiers; PCI endpoints are.
Full record: BATTERY-LOG.md, settlement session.
