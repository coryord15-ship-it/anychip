# AnyChip wave 4 — #9 Break-even solver (Dec 31, 2026)

**Verdict: RAN / CLEAN — the solver reproduces every recorded hand-algebra
crossover it was pointed at, and it honestly reports the two families where
no break-even exists.** Code: `wave4/breakeven_solver.py` (stdlib only,
every constant copied from a named results file; run it to re-derive every
number below).

## Method

One solver function per decision family, fed only measured constants from
our own record:

| Family | Function | Constants from |
|---|---|---|
| A. Per-workload routing (which placement serves a request) | `routing_crossover(pp_a, tg_a, pp_b, tg_b)` | `results-phase-split.json` legs + card-14 rates |
| B. Mid-request phase-split floor | `phasesplit_thresholds(switch_s, saving_ms/tok)` | `RESULTS-phase-split.md` switch table |
| C. Cross-processor split, joints charged | ledger + `split_breakeven_repetitions` | `RESULTS-crossproc.md` (T4), `winners.json` |
| D. Resident split vs single, equal `--n-cpu-moe` | `routing_crossover` | `RESULTS-resident-split.md` (card 14) |
| E. 2:4 sparsity-skip vs dense fp32 | `loglog_crossover` on aspect ratio | `RESULTS-sparsityskip.md` (card 15) |
| F. Packed fp8 speed ordering by shape | ordering scan (no fit) | `results-holdout.json` (T9) |

## Validation — solver vs the recorded hand algebra

- **A reproduces the #1 routing rule exactly.** In-session T13 rates
  (D: pp 517.86 / tg 45.65; P: pp 1508.09 / tg 43.51 tok/s) give
  prompt/gen crossover **0.8481** vs the recorded **0.85×**. Card-14 rates
  give **0.6189** vs the recorded **0.62**. Crossover prompts at reply
  128 / 512 / 4096 come out **109 / 434 / 3474** — the recorded table,
  digit for digit.
- **B reproduces T13's dead window.** Prefill saving 1.268 ms/tok and
  decode saving 1.075 ms/tok fall out of the same rates; at the cheapest
  measured switch (10.53 s) the floor needs prompt > **8,305** tok AND
  generation > **9,792** tok (sum 18,096 > the 16,384-token context) —
  the recorded numbers. At the 32.04 s / 42.57 s switches: 25,269/29,793
  and 33,574/39,585, also as recorded.
- **C reproduces T4's "no split pays at 16 MB."** With joints charged,
  best single member is the CPU alone at 1.75 Gelem/s; best split
  (CPU+5700) is 1.42. The pair's per-run saving vs the best single member
  is **−1.11 ms/run**, so `split_breakeven_repetitions` returns *no finite
  count*: residency repetitions cannot rescue a split that loses per run
  against the best single member. (The pair does beat the 9070 alone per
  run, 5.91 vs 6.66 ms — the solver keeps that distinction, the hand
  verdict's "best single member" phrasing hides it.)
- **D returns "no crossover exists," correctly.** The resident split R is
  slower than S on *both* phases (pp 469.3 vs 485.6, tg 38.77 vs 44.73),
  so there is no prompt/reply mix where it wins; the +3.44 ms/token
  decode joint is a pure tax. A solver that always outputs a number
  would have invented one here.
- **E gives the one clean format/layout crossover the data supports:**
  sparsity-skip break-even at aspect **rows/k ≈ 1.39** (log-log
  interpolation between the two recorded bracketing points: aspect 1.0 →
  0.80×, aspect 4.0 → 2.03×). Labelled two-point interpolation, not a fit;
  the other three recorded points (0.0156→0.47×, 0.0625→0.44×, 0.25→0.52×)
  are all on the losing side, consistent with it.
- **F is a negative result, reported as one.** fp8_e4m3 vs fp8_e3m4 speed
  winner by ascending aspect: e3m4, e4m3, e4m3, e3m4, e3m4 — the ordering
  flips twice, so **no single break-even aspect exists** for that family.
  That is T9's "the ordering shuffles by shape" stated as a solver output.

## What the data does NOT support

- **No error-side format crossover in σ (distribution scale).** The
  e4m3/e3m4 error flip (sim sets vs the real tensor) is real, but the
  synthetic sets' exact values are not on this VM — only their prose
  descriptions — so a σ break-even would be fitted to descriptions, not
  data. Not built.
- **No context-length / load-cost family beyond T13's.** T8 (context
  ladder) was never run (blocked on a Q-tip load), so there are no
  measured constants to feed a solver. Not built.
- Everything else in the record that looks like a crossover (hot-expert
  heat split, batch knee) is either already a fitted config or a pick
  phenomenon — those belong to #31's territory, not cost-ledger algebra.

## Bottom line

The T4/T13 hand algebra is now code: 4 of 6 families reproduce their
recorded verdicts numerically (A, B, C) or structurally (D), one new
crossover is priced (E, aspect ≈1.39 for sparsity-skip), and one family
is proven to have no break-even to find (F). The solver is ready to
price the next placement/split question from constants alone, before
any PC job is designed — which was the queue item's stated purpose.
