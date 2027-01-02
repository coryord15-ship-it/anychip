# AnyChip probes — CPU batch 1 results

Run: job `20261226-033914-anychip-probes-cpu-batch1` on the Windows Joe Link
agent v2.0, Sat Dec 26, 2026, 3:39 AM EST. State **done, exit 0**, single
submission, ~10 s on the box. Job Python 3.12.0; numpy 2.4.4 was present but
the probes are stdlib-only by design, so nothing degraded.

Method: float64 anchor graded FIRST, speed second. Weight formats are graded
by `w_rel_rms` (RMS error of the reconstructed weights vs the originals) and
`dot_rel_rms` (RMS dot error over 8 activation draws, 2048 elements each) —
a single dot of random data can land near zero and make plain rel-error
meaningless, so both metrics are RMS-based. The acc pair uses 8192-element
dots × 4 trials with fp16 inputs and exact products; only the accumulator's
precision differs. Throughput is a 1-second time-boxed pure-Python loop on
the 9900X3D — it ranks arithmetic shapes in emulation, it is NOT hardware
speed. acc_* throughput additionally passes through a Python struct
round-trip per add and is flagged as an emulation artifact in the records.

| type | error vs anchor | throughput (PC) | verdict |
|---|---|---|---|
| anchor_fp64 | 0 (is the anchor) | 42.4 Melem/s | yardstick |
| ternary | w_rel_rms 0.517, dot 0.524 | 25.35 Melem/s | loser as a drop-in format at naive scaling |
| int2 | w_rel_rms 0.627, dot 0.593 | 24.27 Melem/s | loser — beaten by ternary at the same 2 bits |
| int1_binary | w_rel_rms 0.605, dot 0.475 | 30.8 Melem/s | winner of the coarse group per bit |
| split_fp32_bf16 | w_rel_rms 3.5e-09, dot 3.3e-09 | 16.24 Melem/s | winner on correctness |
| fp64_double_single | w_rel_rms 5.4e-16, dot 1.3e-15 | 23.45 Melem/s | winner on correctness (representation) |
| acc_fp16_in_fp32 | dot_rel_rms 9.6e-07, worst 7.6e-06 | 9.42 Melem/s (emulation artifact) | winner |
| acc_fp16_in_fp16 | dot_rel_rms 1.3e-02, worst 7.0e-02 | 8.7 Melem/s (emulation artifact) | loser — unsafe over long dots |

## Per-type lines

- **ternary** — {-1,0,+1} × mean|w|, threshold 0.5·mean|w|, 31.2% zeros.
  Fidelity is coarse (w_rel_rms 0.517): as a naive drop-in weight format it
  loses. The 31% natural zeros are a real sparsity signal, but fidelity at
  this scaling is not code-winner material.
- **int2** — {-2,-1,0,1} × max|w|/2 scored w_rel_rms 0.627, WORSE than
  ternary at the same 2-bit budget. The failure is the scale, not the
  format: max-based scaling lets Gaussian outliers (~4σ) eat the range and
  crushes most weights into {-1,0,1}. A percentile/mean-based scale retest
  is the obvious follow-up; as specified, loser.
- **int1_binary** — sign × mean|w| at HALF the bits of the two above, yet
  the best dot-level fidelity of the coarse group (dot_rel_rms 0.475):
  per-weight error is large (0.605) but symmetric, so it averages out in
  dots. Winner of the coarse group per bit spent.
- **split_fp32_bf16** — weights as 3 bf16 pieces reconstruct to
  w_rel_rms 3.5e-09, max piece error 2.9e-08: fp32-grade fidelity from
  bf16 parts, at 0.38× the anchor's emulated speed (3 mult-adds/elem,
  weights-side split). Correctness winner — the split route to fp32 on
  bf16-only hardware is arithmetically sound. Its speed on real bf16
  tensor hardware is a device-probe question this batch does not settle.
- **fp64_double_single** — f32 hi+lo pairs reconstruct to w_rel_rms
  5.4e-16, i.e. at float64's own machine epsilon, at 0.55× anchor speed
  in emulation. Correctness winner for representation. Caveat: the sums
  were kept in f64, so this grades the representation, not full
  double-single arithmetic (error-free transformations in the dot itself
  are not measured here).
- **acc_fp16_in_fp32** — fp16 inputs accumulated in fp32: dot_rel_rms
  9.6e-07 over 8192-length dots, worst trial 7.6e-06. Winner: fp32
  accumulation makes fp16 inputs safe at this length.
- **acc_fp16_in_fp16** — same inputs, fp16 accumulator: dot_rel_rms
  1.3e-02, worst trial 7.0e-02 — roughly 13,500× worse than fp32
  accumulation. Loser, and the batch's cleanest actionable result: any
  code built from these winners must accumulate in fp32 or better;
  fp16 accumulation over long dots is measurably unsafe.

## What this batch does NOT settle

- No GPU numbers — CPU emulation only, per the batch order.
- Split-format speed on real bf16/fp32 hardware paths (device probes).
- int2 with a sane (non-max) scale; ternary with trained/per-channel scales.
- Full double-single arithmetic inside the dot (only representation graded).
- fp4_e1m2 / fp8_e3m4 remain simulation winners from tonight's sweep;
  they are format-sim types, not in this behavior-probe batch.

Files: `probes.py` (probe module), `run_batch1.py` (submit/poll driver),
`batch1_run.json` (raw agent record), `results-batch1.json` (parsed
records + full job output).
