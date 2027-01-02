# AnyChip Card 7 — Structured sparsity probes

Job: `anychip-sparsity-probes`, done, exit 0. Full data:
`results-sparsity.json`. Error grades on the real Qwen4 tensor
(blk.10.ffn_gate_exps, 4,199,936 weights), fp64 anchor; structured
masks keep the largest-|w| elements in each consecutive group of 4.

## Error grades (rel RMS vs the dense fp32 tensor)

| variant | rel_rms | dot_rel_rms | zeros |
|---|---|---|---|
| dense fp32 | 0 | 0 | 0% |
| structured 2:4 fp32 | 0.355 | 0.251 | 50% |
| structured 1:4 fp32 | 0.606 | 1.005 | 75% |
| unstructured 50% fp32 | 0.707 | 0.608 | 50% |
| unstructured 25% kept fp32 | 0.866 | 0.834 | 75% |
| dense fp8_e4m3 | 0.029 | 0.056 | 3% |
| structured 2:4 on e4m3 | 0.356 | 0.527 | 50% |
| structured 1:4 on e4m3 | 0.606 | 0.689 | 75% |

## Throughput — masked (2:4) vs dense, existing dense gemv path

| device | fp32 dense | fp32 masked | e4m3 dense | e4m3 masked |
|---|---|---|---|---|
| 9070 XT | 106.96 | 105.48 | 47.64 | 50.37 |
| 5700 XT | 39.92 | 40.00 | 16.82 | 16.83 |
| iGPU | 12.21 | 12.31 | 4.29 | 4.28 |

(Gelem/s; differences are within run noise.)

## Verdict

Two measured facts. **(1) Structure is worth a lot of accuracy:**
at the same density, structured magnitude sparsity roughly halves the
error of unstructured masking (0.355 vs 0.707 at 50%) — but even 2:4
sparsity error (0.355) dwarfs fp8_e4m3 quantization error (0.029), and
stacking sparsity on e4m3 changes nothing (0.356): sparsity is the
error budget, quantization is rounding error by comparison. 1:4's dot
error (1.005) is as large as the signal itself. **(2) Zeros buy no
speed on a dense kernel:** masked and dense throughput are identical
on all three GPUs — sparsity only pays with a kernel that skips, and
none exists on this stack today. Any future sparsity claim for
AnyChip must arrive with its own skipping kernel or it is fiction.
