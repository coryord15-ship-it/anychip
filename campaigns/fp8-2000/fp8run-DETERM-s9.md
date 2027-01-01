# DETERM — session-9 serving legs (jobs/serve_torch1.py drift + serve_llama.py)

- **#1824 — median first divergence is at token ~8–9.** First
  mismatched token per prompt (FP8 vs BF16 greedy, 8 prompts):
  12, 1, 9, 8, 36, 0, 3, 17 — median 8.5. Divergence is an
  early-token phenomenon; a generation that survives the first
  dozen tokens aligned is not thereby safe (prompt 4 holds to 36),
  but the typical break comes fast.
- **#1825 — identical requests give identical text: match rate 1.0.**
  Llama leg: the same greedy request repeated returns the identical
  response (repeat_identical), and the seeded sampled request also
  reproduces exactly. FP8-class serving in this stack carries no
  request-level nondeterminism.
- **#1852 — at temperature zero, FP8 repeats are exact: match 1.0.**
  greedy_repeat_match = true across repeats on the llama leg; the
  torch engine's greedy path is likewise deterministic at fixed
  batch composition (the batch-composition caveat is #1689's, and
  it is a batching effect, not a temperature-zero FP8 effect).
- **#1853 — FP8 nondeterminism and sampling randomness separate
  cleanly — because the FP8 side contributes none.** Fixed seed:
  outputs reproduce exactly (the sampled match above). Varied seed:
  outputs diverge by sampling alone. There is no residual FP8
  nondeterminism term to distinguish.
- **#1854 — fixing every seed achieves full reproducibility on the
  measured stack: rate 1.0.** Repeat, seeded-sample, and
  across-restart match rates are all 1.0 in the llama legs
  (restart_identical = true). End-to-end seeded reproducibility
  holds for this serving stack as configured.
