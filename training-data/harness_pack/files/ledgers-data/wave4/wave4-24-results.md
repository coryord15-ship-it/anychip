# AnyChip wave 4 — #24 Attention-path grading (Dec 31, 2026)

**Verdict: RAN — on the HIP llama.cpp build, Flash Attention is a prefill feature: +47% at pp4096 and +74% at pp16384, but only +2.3–2.5% on decode. If a serving config leaves FA off, it taxes prompt processing, not generation.** Raw: PC ~/wave4-results-s1b/results.jsonl (llama-bench, Glimmer Q3_K_M, RX 9070 XT, ROCR_VISIBLE_DEVICES=0, f16 KV).

| Test | FA on | FA off | Delta |
|---|---|---|---|
| pp4096 | 1363.94 t/s | 926.21 t/s | **+47.3%** |
| pp16384 | 1291.70 t/s | 742.27 t/s | **+74.0%** |
| tg128 (after pp4096) | 37.94 t/s | 37.07 t/s | +2.3% |
| tg128 (after pp16384) | 38.00 t/s | 37.08 t/s | +2.5% |

The gap grows with prompt length exactly as attention's share of prefill grows; decode is memory-bound on weights (Q3_K_M at ~38 t/s), so the attention path barely matters there. Note the enabling condition: the stock 3-GPU enumeration segfaulted every run (S1) — all numbers here are with the ledger's ROCR_VISIBLE_DEVICES=0 isolation. The Vulkan attention leg was not run in the original wave (the Linux HIP build was the serving stack under grade; recorded as not-run, not as a gap in the verdict above) — it ran in the follow-through below.

## Vulkan leg (follow-through, Dec 31)

**Verdict: on the Vulkan backend, Flash Attention is nearly a no-op (+1.9–2.1% prefill, +0.3–1.4% decode) — and the whole Vulkan lane is far slower than HIP on this model: ~31–32% of HIP prefill speed, ~50% of HIP decode.** Build job 20261231-153425, bench job 20261231-153623; raw: PC ~/wave4-results-follow-vk/results.jsonl. VRAM verified back at baseline (166,440,960 B on GPU0) in the follow-up check job 20261231-155220 (the bench job's own final reading, 3,295,649,792 B, caught the last bench process still exiting).

Build: separate tree at PC ~/wave4-llama-vk/ — a copy of the HIP tree's source (~/wave4-llama/src), configured `cmake -DGGML_VULKAN=ON -DGGML_HIP=OFF`, llama-bench target only. The HIP tree was not touched. Source commit 6ea86e8 (cmake reports "6ea86e8-dirty"; the source tree carries no .git, so the binary-reported commit is the record, same as the HIP build).

Device selection by name: ggml_vulkan enumerated 3 devices — **0 = AMD Radeon RX 9070 XT (RADV GFX1201)**, 1 = AMD Radeon RX 5700 XT (RADV NAVI10), 2 = AMD Radeon Graphics (RADV RAPHAEL_MENDOCINO) — and the 9070 XT was selected explicitly via GGML_VULKAN_DEVICE=0. Note the Vulkan numbering here happens to match the vulkaninfo order (9070 first) but not HIP's device semantics; selection was by the enumerated name, not by assumed index. RADV / Mesa 25.2.8 driver. Same four benches as the HIP leg: llama-bench, Glimmer Q3_K_M, -ngl 99, f16 KV.

| Test | Vulkan FA on | Vulkan FA off | Vulkan FA delta | HIP FA on (from above) |
|---|---|---|---|---|
| pp4096 | 425.86 t/s | 417.89 t/s | +1.9% | 1363.94 t/s |
| pp16384 | 415.03 t/s | 406.68 t/s | +2.1% | 1291.70 t/s |
| tg128 (after pp4096) | 18.94 t/s | 18.89 t/s | +0.3% | 37.94 t/s |
| tg128 (after pp16384) | 19.09 t/s | 18.83 t/s | +1.4% | 38.00 t/s |

Reading: the HIP FA story (+47%/+74% prefill) does not transfer to the Vulkan backend — there the attention path choice is worth ~2%, because the lane is bottlenecked elsewhere (prefill is flat ~415–426 t/s across both prompt sizes and both FA settings, i.e. something other than attention or prompt length is the wall). FA is supported and runs on this Vulkan build; it just doesn't buy anything. For serving Glimmer on this card, HIP is the lane by 3.2× on prefill and 2× on decode.
