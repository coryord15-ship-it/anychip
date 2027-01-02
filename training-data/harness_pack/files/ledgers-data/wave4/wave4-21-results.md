# AnyChip wave 4 — #21 KV-cache / indexer ablation (Dec 31, 2026)

**Verdict: RAN — on Glimmer (2 KV heads), KV quantization is a memory tool, not a speed tool: q8_0 saves 47% of KV bytes and q4_0 72%, at a flat ~3% decode tax and zero prefill cost, at both 16k and 32k context.** Raw: PC ~/wave4-results-s1b/results.jsonl + ~/wave4-results-s1c/results.jsonl (llama-bench, Glimmer Q3_K_M, RX 9070 XT, FA on, ROCR_VISIBLE_DEVICES=0). VRAM verified back at baseline (166,440,960 B on GPU0) after every run.

## KV size (analytic from the GGUF header: 52 layers × 2 KV heads × (128 K + 128 V) dims)
| KV type | Bytes/token | At 16,384 tok | At 32,768 tok |
|---|---|---|---|
| f16 | 53,248 | 832 MiB | 1.66 GiB |
| q8_0 | 28,288 | 442 MiB | 0.86 GiB |
| q4_0 | 14,976 | 234 MiB | 0.46 GiB |

(Upper bound: layers under the 2048-token sliding window cap below this in llama.cpp's handling.)

## Measured speed (llama-bench, tg128 after full prefill)
| Context | f16 pp / tg | q8_0 pp / tg | q4_0 pp / tg |
|---|---|---|---|
| 16,384 | 1287.69 / 38.00 | 1288.76 / 36.91 (−2.9%) | 1288.31 / 36.83 (−3.1%) |
| 32,768 | 1235.59 / 38.01 | 1234.57 / 36.92 (−2.9%) | 1236.02 / 36.81 (−3.2%) |

(The q4_0 32,768 speed cell was filled in the Dec 31 follow-through, job 20261231-153057: pp32768 1236.02 ± 0.57 t/s, tg128 36.81 ± 0.02 t/s — same ~3% decode tax, zero prefill cost, exactly on the pattern above. VRAM verified back at baseline after the run.)

## Reading
Glimmer's GQA is extreme (32 Q heads sharing 2 KV heads), so its KV cache is small and decode is weight-bandwidth-bound — KV dtype moves decode by a constant ~3% (dequant overhead), independent of context. The trade is worth it exactly when the saved ~0.8–1.2 GiB is the difference between fitting and not fitting; it is never a speed win on this architecture. Models with more KV heads would show a different balance — this verdict is Glimmer-shaped, and says so.

## Needle leg (follow-through, Dec 31)

**Verdict: KV quantization costs no needle recall on Glimmer — 18/18 cells pass, plus the control.** Jobs 20261231-152305 (16k) and 20261231-152630 (32k); raw: PC ~/wave4-results-follow-needle/results_a.jsonl + results_b.jsonl. VRAM verified back at baseline (166,440,960 B on GPU0) after each part (the 16k part's in-job final reading caught a just-exiting process at 360,431,616 B; the follow-up check job 20261231-152556 confirmed baseline with no lingering llama processes).

Method: llama-cli (same HIP build, commit 6ea86e8), temperature 0, seed 42, FA on, -ngl 99, ROCR_VISIBLE_DEVICES=0, --cache-type-k/--cache-type-v set per cell. Needle sentence, verbatim: "The special passcode for the archive is ZEPHYR-4815." Final prompt: "Question: What is the special passcode for the archive? Answer with the code only." Pass = the exact code string in the generated output (every passing generation was exactly `ZEPHYR-4815`, nothing else). Haystack: eight neutral filler sentences cycled deterministically. Prompt token counts are llama.cpp's own, measured with the same build's llama-server /tokenize endpoint (CPU-only load, killed before the GPU runs): 15,530 tokens for the 16,384-context cells, 30,554 for the 32,768-context cells, 470 for the control — i.e. ~95% / ~93% fill, the shortfall being BPE boundary merges vs the per-sentence estimate used to build the prompts. Depths are the nominal 10% / 50% / 90% insertion points by token budget. Two harness notes: this build's llama-cli is the chat-UI front end, so `--reasoning-budget 0` was required for a direct answer (with thinking on, the model rambles through the haystack and truncates before answering — the first control attempt failed for exactly that reason, harness not model); and the 32k prompts went in via `-f` file because a ~200 KB `-p` argument exceeds the per-argument OS limit (first 32k attempt, job 20261231-152601, died on "Argument list too long" before any run).

| Context (prompt tokens) | KV | Depth 10% | Depth 50% | Depth 90% |
|---|---|---|---|---|
| 16,384 (15,530) | f16 | PASS | PASS | PASS |
| 16,384 (15,530) | q8_0 | PASS | PASS | PASS |
| 16,384 (15,530) | q4_0 | PASS | PASS | PASS |
| 32,768 (30,554) | f16 | PASS | PASS | PASS |
| 32,768 (30,554) | q8_0 | PASS | PASS | PASS |
| 32,768 (30,554) | q4_0 | PASS | PASS | PASS |
| control, ~500 (470), -c 2048 | f16 | — | PASS | — |

So on this axis the q4_0 cache's 72% byte saving is free at both contexts and all depths: the ~3% decode tax measured above is the whole cost of KV quantization on Glimmer. (One needle, one code, one prompt shape — a single-needle recall grade, not a multi-needle or distractor grade.)
