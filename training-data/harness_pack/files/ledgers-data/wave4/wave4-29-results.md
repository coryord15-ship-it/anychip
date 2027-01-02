# AnyChip wave 4 — #29 Pre-assembly shard gate, retrospective (Dec 31, 2026)

**Verdict: RAN (retrospective) / NO SHARD WOULD HAVE BEEN FLAGGED — the gate Cory declined would have changed nothing on the Glimmer encode; all 12 shards sit within 0.1% of each other.** Data: the kept per-shard manifests (doors/glimmer/shadow/manifest-0..11.json) — shards were NOT gone, so the retrospective grade ran in full. Raw: PC ~/wave4-results-t/results.jsonl (phase p29).

## Per-shard params-weighted mean rel-L2 (recipe tensors)
| Shard | Tensors | Weighted mean | Max tensor | Max rel-L2 |
|---|---|---|---|---|
| 0 | 40 | 0.15065 | blk.48.attn_output | 0.15167 |
| 1 | 23 | 0.15062 | blk.9.attn_output | 0.15121 |
| 2 | 38 | 0.15068 | blk.43.attn_output | 0.15210 |
| 3 | 26 | 0.15059 | blk.0.attn_v | 0.15066 |
| 4 | 41 | 0.15065 | blk.26.attn_output | 0.15203 |
| 5 | 25 | 0.15060 | blk.3.attn_k | 0.15070 |
| 6 | 39 | 0.15066 | blk.27.attn_output | 0.15189 |
| 7 | 29 | 0.15060 | blk.12.attn_k | 0.15071 |
| 8 | 36 | 0.15067 | blk.34.attn_output | 0.15214 |
| 9 | 22 | 0.15060 | blk.21.attn_q | 0.15064 |
| 10 | 39 | 0.15066 | blk.35.attn_output | 0.15250 |
| 11 | 28 | 0.15062 | blk.0.attn_output | 0.15142 |

Median shard mean 0.15064 (= the assembled file's recorded 0.15064). Gate rule (>1.5× median): **0 of 12 shards flagged**; worst shard is 1.0003× the median. Per-tensor max is 0.15250 — no tensor anywhere near 1.5× either.

## Spot verification
Three parts decoded independently from their .q8 bytes and compared against the master F16: blk.1.attn_k manifest 0.15065 vs decoded 0.15074; blk.3.ffn_up 0.15060 vs 0.15069; blk.4.ffn_down 0.15056 vs 0.15066. Manifest numbers are honest (≤0.0001 decode delta, from the Q8 container's own rounding).

## Bottom line
The recipe's error is eerily uniform — a property of the shared codebook, not of any shard (see #26: the same book gives 0.1504–0.1508 on a different model entirely). A shard gate guards against a failure mode this recipe does not have. Cory's assemble-straight call stands, and now it is graded, not just taken.
