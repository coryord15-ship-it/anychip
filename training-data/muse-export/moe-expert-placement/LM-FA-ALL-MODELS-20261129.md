# LM Studio Flash Attention — Applied to All Remaining Models

**Date:** Nov 29, 2026, ~10:42 AM EST
**Order (Cory):** turn flash attention on for the other LM Studio models too (the Q3 was done earlier today — see LM-FA-FIX-APPLIED-20261129.md — and was not touched).
**Method:** for each concrete model config under `~\.lmstudio\.internal\user-concrete-model-default-config\`, back up first (same path + `.bak-20261129`, byte-verified against the original before any edit), then add the single field `llm.load.llama.flashAttention: true` — the same field the GUI's "Flash Attention" checkbox writes. After each patch the config was re-read and diffed field-by-field: **in every patched config the only changed key was the FA field** — all other settings (context lengths, thread counts, and the Q4's offloadRatio 0.85 included) are exactly as found. No offloadRatio was raised anywhere.
**Job:** `20261129-104216-lm-fa-all-models` (exit 0). Script: `~/workspace/joe-link/lm-fa-all-models.py`.

## Results — 20 configs found, 19 patched, 1 already done

FA before = "absent" means the field was not in the config at all (schema default false → spawn `--flash-attn off`). Backup path for every patched row is the config path + `.bak-20261129`.

| # | Model config (relative to config root) | Config found | FA before | FA after |
|---|---|---|---|---|
| 1 | AI-conn\GLM-4.7-Flash-Uncensored-HauhauCS-Balanced\…-Q4_K_M.gguf.json | yes | absent | **true** (patched) |
| 2 | AnkitAI\Parable-Granite-4.1-8B-Claude-Fable-5-GGUF\…-Q8_0.gguf.json | yes | absent | **true** (patched) |
| 3 | Brian6145\Qwen3.6-27B-Claude-Opus-DeepSeek-Distilled-Imatrix-MTP-GGUF\…-Q3_K_M.gguf.json | yes | absent | **true** (patched) |
| 4 | DavidAU\Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF\…-Q4_K_M.gguf.json | yes | absent | **true** (patched) |
| 5 | HauhauCS\Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF\…-Q3_K_P.gguf.json | yes | absent | **true** (patched) |
| 6 | HauhauCS\Qwen3.8-27B-Uncensored-HauhauCS-Aggressive-MTP-GGUF\…-Q4_K_P.gguf.json | yes | absent | **true** (patched) |
| 7 | Jackrong\Qwopus3.6-27B-Coder-Compat-MTP-GGUF\…-Q4_K_M.gguf.json | yes | absent | **true** (patched) |
| 8 | ManniX-ITA\Qwen3.6-27B-A3B-CoderX-MTP-GGUF\…-Q4_K_M.gguf.json | yes | absent | **true** (patched) |
| 9 | bartowski\NousResearch_Hermes-4-14B-GGUF\…-Q6_K_L.gguf.json | yes | absent | **true** (patched) |
| 10 | bartowski\mistralai_Devstral-Small-2-24B-Instruct-2512-GGUF\…-Q4_K_M.gguf.json | yes | absent | **true** (patched) |
| 11 | ggml-org\gemma-4-12B-it-GGUF\…-Q8_0.gguf.json | yes | absent | **true** (patched) |
| 12 | kintsugicollective\atlas-v9-gemma4-12b-q4-k-m-gguf\atlas-v7-31b-Q4_K_M.gguf.json | yes | absent | **true** (patched) |
| 13 | lmstudio-community\Qwen3-Coder-30B-A3B-Instruct-GGUF\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf.json (the Q4) | yes | absent | **true** (patched; offloadRatio 0.85 verified unchanged) |
| 14 | lmstudio-community\Qwen3-VL-8B-Instruct-GGUF\Qwen3-VL-8B-Instruct-Q4_K_M.gguf.json (the judge) | yes | absent | **true** (patched; also the verification model below) |
| 15 | nerkyor\Qwen3.8-27B-Coder390-EfficientThink-…-GGUF-NInfer\…-Q4LynnStyle-MTP.gguf.json | yes | absent | **true** (patched) |
| 16 | reedmayhew\Grok-3-gemma3-12B-distilled\gemma-3-finetune.Q8_0.gguf.json | yes | absent | **true** (patched) |
| 17 | sky3c\Qwen3.8-27B-TURBO-Fable-Cold-Fusion-735-882-Heretic-Uncensored-NEO-CODER-MAX-MTP-GGUF\…-Q4_K_S.gguf.json | yes | absent | **true** (patched) |
| 18 | unsloth\Qwen3-Coder-30B-A3B-Instruct-GGUF\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf.json (the Q3) | yes | **true** | **true** (skipped — already done this morning, untouched) |
| 19 | unsloth\Qwen3.6-35B-A3B-GGUF\Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf.json | yes | absent | **true** (patched) |
| 20 | unsloth\Qwen3.8-27B-GGUF\Qwen3.8-27B-UD-Q4_K_M.gguf.json | yes | absent | **true** (patched) |

## No config yet — nothing created for these

GGUF files found under `~\.lmstudio\models\` with no matching concrete config. Per orders, no config files were created; each needs the Flash Attention checkbox ticked once in the GUI (or a first customized load) before the field can exist:

- **`lmstudio-community\gpt-oss-20b-GGUF\gpt-oss-20b-MXFP4.gguf`** (openai/gpt-oss-20b) — a real loadable model with no config yet.
- The other three are mmproj vision-projector companion files, not standalone models — they load alongside their parent model and don't carry their own load config: `lmstudio-community\Qwen3-VL-8B-Instruct-GGUF\mmproj-Qwen3-VL-8B-Instruct-F16.gguf`, `unsloth\Qwen3.6-35B-A3B-GGUF\mmproj-F32.gguf`, `unsloth\Qwen3.8-27B-GGUF\mmproj-F16.gguf`.

## Verification — judge model, end to end (PASS)

- Target: the judge, qwen3-vl-8b-instruct (config #14 above) — the smallest patched model; the 30B Q4 was not loaded.
- Clean-machine gate before load: LM Studio empty (nothing loaded), RAM free 21.0 GB, GPU 624 MB dedicated / 83 MB shared — PASS.
- JIT-loaded via the LM Studio API; the spawned llama-server command line (ROCm backend 2.83.0, loading `Qwen3-VL-8B-Instruct-Q4_K_M.gguf`) **carries `--flash-attn on`** — the patched field took effect on a real spawn, same as the Q3 this morning.
- One short prompt answered normally.
- Unloaded via `lms unload --all`; final state: **LM Studio running empty**, no models loaded, GPU back at idle baseline (624 / 83 MB), RAM free 21.0 GB.

## Reversal

Per model: delete the `llm.load.llama.flashAttention` field from its config, or restore that config's `.bak-20261129` backup.
