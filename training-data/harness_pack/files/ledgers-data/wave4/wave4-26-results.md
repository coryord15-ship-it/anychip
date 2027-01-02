# AnyChip wave 4 — #26 Codebook portability grade (Dec 31, 2026)

**Verdict: RAN / FINDING — the trellis shared codebook is fully portable: it encodes a different model (Qwen4) at the same error it encodes its home model (Glimmer). The book's error is a property of the book + Hadamard rotation, not of the model it was trained on.** Raw: PC ~/wave4-results-t7 + ~/wave4-results-t8 results.jsonl. Pipeline reconstructed exactly from the kept encode code (doors_lib.encode_matrix + step1b_lib + codebook_trellis_shared_had.npy), CPU-only, no model load.

## Control (home model, home book) — pipeline verified
512-row slices, shared book:
- Glimmer blk.0.attn_q: **0.15056** (manifest full-tensor: 0.15065)
- Glimmer blk.0.ffn_down: **0.15049**
The reconstruction reproduces the recorded home numbers to ~0.0001 — the grade below is the real pipeline, not a re-implementation.

## Transfer (Qwen4 tensors, Glimmer-trained book)
- blk.0.attn_qkv_gate (512×2048): **0.15038**
- blk.20.attn_qkv_gate: **0.15045**
- blk.20.ffn_gate_shexp: **0.15053**
- blk.20.ffn_down_exps[expert 0] (512×512): **0.15084**

Every Qwen4 tensor lands within ±0.0005 of the Glimmer home band (0.15049–0.15056). Attention, FFN, shared-expert and routed-expert tensors all behave the same.

## What this does to the open lever
The Dec 30 bias/gain audit left "per-model codebook" as the only lever that might buy back the quantizer's perplexity miss. Portability cuts both ways on that hope: a book that is already model-agnostic in effect leaves little model-specific slack for a per-model book to capture. The 0.1506 plateau looks like the recipe's floor at 3.067 bpw, not a Glimmer mismatch. (Stated as evidence, not proof — a per-model book was not trained here; but the burden of evidence has shifted.)
