# AnyChip wave 4 — #30 Concurrent-session grading (Dec 31, 2026)

**Verdict: RAN — llama-server scales sub-linearly but usefully on one 9070 XT: aggregate throughput 33.6 → 63.1 → 104.3 t/s at 1/2/4 parallel sessions (1.88× and 3.10×), while per-session speed degrades gently (36.6 → 34.4 → 30.0 t/s).** Raw: PC ~/wave4-results-s2/results.jsonl (phase p30). Glimmer Q3_K_M, -ngl 99, -c 8192, ROCR_VISIBLE_DEVICES=0; each session: ~800-token prompt, 128 generated tokens, temperature 0. VRAM verified back at baseline (166,440,960 B) after each server shutdown — bounded loads, clean unloads.

| Parallel | Per-session tg (t/s) | Aggregate (t/s) | Aggregate scaling | Per-session cost |
|---|---|---|---|---|
| 1 | 36.61 | 33.64 | 1.00× | — |
| 2 | 34.38 / 34.38 | 63.13 | 1.88× | −6.1% |
| 4 | 29.73–30.22 | 104.27 | 3.10× | −18.0% |

Decode on a single stream leaves the GPU under-fed at batch 1 (see #42: decode shapes are small); batching sessions recovers real throughput. Four sessions triple the work done for a fifth off each session's speed — the right trade for any multi-user serving on this card, and the ceiling is set by weight bandwidth (the model is re-read per batched step), not by scheduling overhead at these counts. The 8-session leg was not run in the original wave (4 was the top of the planned ladder; recorded as not-run) — it ran in the follow-through below.

## 8-session leg (follow-through, Dec 31)

Job 20261231-153358; raw: PC ~/wave4-results-follow-p30/results.jsonl. Same protocol as the original legs exactly (job_s2.py p30: llama-server, Glimmer Q3_K_M, -ngl 99, -c 8192, ROCR_VISIBLE_DEVICES=0, ~800-token prompt — 155 prompt tokens as tokenized by the server — 128 generated tokens, temperature 0, one server at -np 8). VRAM verified back at baseline (166,440,960 B) after shutdown.

| Parallel | Per-session tg (t/s) | Aggregate (t/s) | Aggregate scaling | Per-session cost |
|---|---|---|---|---|
| 8 | 19.48–19.71 | 134.33 | 3.99× | −46.3% |

The ladder's knee is between 4 and 8: aggregate still grows (104.3 → 134.3 t/s, +29%) but the easy scaling is spent — doubling sessions from 4 to 8 buys less than a third more throughput while each session drops from ~30 to ~19.7 t/s (−46% vs single-session). Eight seats are servable on one 9070 XT, but past 4 the trade turns from "nearly free capacity" into splitting a fixed pie.
