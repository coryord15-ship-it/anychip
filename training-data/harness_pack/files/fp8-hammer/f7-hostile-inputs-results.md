# F7 — Hostile inputs in FP8: results (Dec 31, 2026)

96/96 cells, 140 s, zero watchdog kills. Fills {rand, wide-range,
denormal-heavy, floored} × K ∈ {4096, 65536, 262144} × NN/NT × both
formats, per-cell 120 s timeout. Raw: PC `~/fp8-hammer/results/
f7.jsonl`.

## Verdict: the #44 disease does not exist in FP8

Wave-4 #44 found FP16 NT at K ≥ 65536 to be input-fragile: rand/wide
inputs hung (>240 s, 6/6 rows) and denormal-heavy inputs completed
with rel-L2 = 1.0 (silently all-wrong). **In FP8, none of that
reproduces:**

- **No hangs.** Every cell completed; the slowest stretch was ~27 s
  for a 10-cell group. The 120 s watchdog never fired.
- **No errors, no wrong results.** Worst rel-L2 anywhere in the
  family: **1.64×10⁻⁴** (e5m2 NN, wide fill, K=262144) — four orders
  of magnitude below the 0.08 SUSPECT line. Denormal-heavy cells read
  exactly 0.0 against the stored-input reference at every K.
- One honest wrinkle: at 128×128×262144 NT, the heuristic pick is
  worse than the best candidate on *both* axes at once — ~4.3× slower
  and ~5–8× the error (1.4×10⁻⁴ vs 1.7×10⁻⁵). Both errors are
  negligible in absolute terms; the pattern (pick quality degrading
  at extreme K in NT) matches F1's long-K tail.

Whatever mechanism made FP16 fragile to input distribution at long K
(the wave-4 record deliberately left it unestablished), the FP8
kernel set does not share it on this grid.
