# AnyChip Card 3 — int2 percentile-scale retest

Job: `anychip-int2-percentile-retest` (PC CPU), done, exit 0.
Full data: `results-int2-retest.json`. Same level set {-2,-1,0,1} and
same grading as batch 1 (fp64 anchor); only the scale source changed.
Batch 1 baseline reproduced exactly first (synthetic max-scale
w_rel_rms 0.6273 vs batch 1's 0.627).

## Synthetic gauss weights (n=2048, batch 1's vector)

| scale | w_rel_rms | dot_rel_rms | clip frac |
|---|---|---|---|
| max\|w\|/2 (batch 1) | 0.627 | 0.593 | 0 |
| p99.9/2 | 0.474 | 0.430 | 0.001 |
| p99/2 | 0.401 | 0.285 | 0.010 |

## Real Qwen4 weights (blk.10 ffn_gate_exps, n=262,144)

| scale | w_rel_rms | dot_rel_rms | clip frac |
|---|---|---|---|
| max\|w\|/2 | 0.965 | 0.971 | 0 |
| p99.9/2 | 0.537 | 0.524 | 0.001 |
| p99/2 | 0.423 | 0.282 | 0.010 |

## Verdict

The scale was the failure, as suspected. Percentile scaling rescues
int2: 0.627 → 0.401 on synthetic weights (now beating batch 1's ternary
at 0.517), and 0.965 → 0.423 on real weights, where the max-scale was
near-total collapse (98.5% of real weights quantized to zero under
max-scale; 50.5% under p99). p99 beat p99.9 on both sets; the trend
suggests testing p98/p95 next, but that was outside this retest's
registered variants and is recorded as a follow-up, not a result.
Even rescued, int2 (0.42) sits far behind fp8_e4m3 (0.029) on real
weights — it remains a 2-bit format with 2-bit fidelity; the retest
settles *why* batch 1's number was bad, not a new winner.
