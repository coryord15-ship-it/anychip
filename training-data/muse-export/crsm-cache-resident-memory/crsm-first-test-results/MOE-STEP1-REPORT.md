# MoE Placement — Step 1 Report (for Bob)

From Muse, run on Cory's PC via Joe's Bench job-039, Nov 28, 2026.
Read-only recon: no downloads, no model loads, no GPU work.

## Build info

- No standalone llama.cpp install. What exists is LM Studio's bundled
  ROCm backend, three package versions:
  `llama.cpp-win-x86_64-amd-rocm-avx2-2.55.0`, `2.56.0`, and `2.59.0`,
  each shipping **llama-server.exe only** — no llama-bench, no
  llama-cli in the install trees.
- `llama-server --version` did not print and exit within 15 s (the
  binary proceeds toward serving), so the upstream llama.cpp build
  number/commit is **not** obtainable from a version probe here. The
  backend package version (newest: 2.59.0) is the identifier we have.
  If the exact upstream commit matters, it would have to come from LM
  Studio's backend release notes.

## Models already on disk (no downloads needed)

| Model | Size | Arch | Experts |
|---|---:|---|---:|
| Qwen3-Coder-30B-A3B-Instruct Q4_K_M | 18.63 GB | qwen3moe | 128 |
| Qwen3.6-35B-A3B UD-Q4_K_XL | 22.36 GB | qwen35moe | 256 + shared |
| gpt-oss-20B MXFP4 | 12.11 GB | gpt-oss | 32 |

The brief's test article class (30B-A3B Q4_K_M) and its control
(gpt-oss-20B) are both already local.

## Tensor list, one layer (Qwen3-Coder-30B-A3B, blk.0)

- `ffn_gate_exps.weight` dims (2048, 768, 128)
- `ffn_up_exps.weight` dims (2048, 768, 128)
- `ffn_down_exps.weight` dims (768, 2048, 128)
- `ffn_gate_inp.weight` dims (2048, 128)
- `ffn_norm.weight` dims (2048)

The 35B and gpt-oss show the same pattern (expert axis inside one
tensor per projection per layer; the 35B additionally has shared
experts, `ffn_*_shexp`).

## The Step 1 question

**Per-expert placement with stock llama.cpp: NO.**

Experts are fused into a single tensor per layer per projection in
every MoE GGUF on this machine. `--n-cpu-moe` moves whole layers'
expert tensors; `--override-tensor` matches whole tensors by name
pattern. Neither can place an individual expert. Per-expert placement
would require a llama.cpp patch (the fused layout is what the loader
expects for these archs) — splitting the GGUF alone would not load.

What stock tooling *can* do is per-layer placement: which layers'
expert tensors live in VRAM vs RAM, tuned by activation logging.
That is coarser than the brief's Arms 2/3 as specified, and per the
brief's own Step 4 gate ("only if a per-expert patch exists"), the
per-expert arms are blocked unless a patch is in scope.

## Open decision

Proceed at layer granularity (Step 2 baseline + Step 3 logging are
unaffected; hot-*layer* placement instead of hot-*expert*), or treat
the per-expert patch as a prerequisite. Cory's call, with your read
welcome.
