# AnyChip Card 11 — Winners into code

Landed in `~/workspace/anychip-probes/` (the repo itself is
untouched — committing it is Cory's word):

- **`winners.json`** — the winners registry: 8 confirmed rules with
  their evidence (batch, job, numbers), 5 rejected candidates with
  the reason each died, and the still-open list.
- **`winners.py`** — the rules as enforced code in the staging
  quantizer path: `pick_fp8()` returns fp8_e4m3; `quantize_weights`
  **raises** on bare fp4 (per-block scales are mandatory);
  `check_accumulator` / `safe_dot` **raise** on fp16 accumulation;
  `quantize_int2_percentile` implements the p99 scale;
  `split3` / `reconstruct3` implement the 3xBF16 split.
- **`test_winners.py`** — 6 tests, all passing, proving enforcement
  and reproducing the measured numbers from the module's own code:
  fp8 pick is e4m3 with the registry ordering intact; bare fp4 is
  refused and measures >0.9 rel RMS while the blocked path rescues
  it below 0.35; fp16 accumulation is refused by both guards; the
  int2 percentile path reproduces the retest numbers on batch 1's
  own vector (0.401 vs 0.627); the split3 reconstruction is exact
  for fp32 inputs.

The rejected shelf matters as much as the winners: fp8_e3m4 and
fp4_e1m2 (the simulation's two champions) are recorded as rejected
on real-tensor evidence, so no future session re-crowns them from
the old simulation report. When Cory calls Step 1b, this module is
the format layer it starts from.
