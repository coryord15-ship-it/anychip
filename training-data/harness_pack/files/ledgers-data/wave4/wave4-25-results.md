# AnyChip wave 4 — #25 Quant-file completeness census (Dec 31, 2026)

**Verdict: RAN / CLEAN — every derived Glimmer file is tensor-complete against the master F16 (0 missing, 0 extra); the census also prices exactly what each file keeps and exposes one unnamed tensor type in the Qwen4 files.** Raw: PC ~/wave4-results-t/results.jsonl + ~/wave4-results-t2/results.jsonl (doors_lib header parser, CPU/disk only).

## Glimmer 1.5 (master: 731 tensors, 27,854,794,240 params, F16, 55.71 GB, 16.005 bpw effective)
| File | Bytes | Eff. bpw | Tensors | Missing vs master | Extra |
|---|---|---|---|---|---|
| Master F16 | 55,706,779,648 (F16 data) + F32 norms | 16.005 | 731 (418 F16 + 313 F32) | — | — |
| Q4_K_M baseline | 16,935,315,776 | 4.864 | 731 (365 Q4_K + 53 Q6_K + 313 F32) | 0 | 0 |
| Q8 shadow container | 29,612,968,160 | 8.505 | 731 (418 Q8_0 + 313 F32) | 0 | 0 |
| Particle Q3_K_M (running build) | 13,680,527,584 | 3.929 | 731 (261 Q3_K + 151 Q4_K + 5 Q5_K + 1 Q6_K + 313 F32) | 0 | 0 |

No tensor is silently dropped or renamed in any derived Glimmer file — including the embedding tables the recipe excludes (they ride along in their container formats; the recipe exclusion in doors_lib is about the trellis encode, not file completeness).

## Qwen4 (for scale)
- F16 master (auth-phase2): 912 tensors, 56,376,690,560 params, 112.81 GB, 16.008 bpw. Contains **22 tensors of GGUF type id 30**, a type doors_lib's table does not name (ids run …29=BF16) — 14,417,920 params total, present in the F16, the Q8 trunkmix (22), and the UD-Q4_K_M (24 across shards). These are the qwen4exp per-layer-embedding tensors; the point for the census is that a header parser with an incomplete type table still counts them correctly by offset arithmetic, but any tool that dispatches on type NAME will mishandle them.
- Q8_0 trunkmix: 59.99 GB, 8.513 bpw, 912 tensors (554 Q8_0 + 335 F32 + 22 T30 + 1 F16).
- UD-Q4_K_M (2 shards): 911 + 1 tensors = 912 in union; shard 2 is a single 20.48 B-param IQ4_NL tensor (the embedding giant rides its own shard at exactly 4.5 bpw). **Reconciliation with the queue entry's premise:** the "Q4_K_M lacks the 20.48B-weight PLE tensor (35.9B of 56.4B weights in file)" line matches shard 1 ALONE (35.9B params) — across both shards the UD set is complete and the embedding tensor is present as shard 2. Whether a different (non-UD) Q4_K_M file lacks it was not tested here; the UD file Cory actually runs does not.

## Method note
Per-tensor stored bytes were derived from offset deltas (next tensor's offset − this offset; last tensor to EOF), so the bpw figures are exact file arithmetic, not type-table estimates.
