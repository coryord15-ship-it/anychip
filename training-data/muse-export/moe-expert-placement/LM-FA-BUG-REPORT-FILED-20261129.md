# LM Studio Flash-Attention Bug Report — READY TO FILE (not yet filed)

**Status:** Draft prepared Nov 29, 2026. One filing attempt was made via the GitHub connector on Nov 29, 2026, but the connector's write-approval prompt was declined, so **no issue was created**. This is the corrected, ready-to-file text (novelty framing corrected per Bob's Nov 29 review #14; checks applied per Bob's review #15 — see notes at the bottom).

**Pre-posting checklist (filing day, per Bob review #15):**
1. Re-search the tracker just before posting for "flash attention ROCm" and "flash-attn off" (confirm still no duplicate).
2. House rule: the full text of this draft goes to Bob for a final pass first; then Cory gives the go; it is posted **once**.
3. Not done, and a separate Cory decision: a live reproduction on LM Studio 0.4.29 (e.g. capturing the spawn line for a model with no FA field set). Until/unless that happens, the draft claims only what was observed on 0.4.28+2.

**File at:** https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues (repo: `lmstudio-ai/lmstudio-bug-tracker`)

**Title:**
ROCm backend spawns llama-server with --flash-attn off; Flash Attention defaults off for ROCm (CUDA got default-on in 0.3.31, Vulkan/Metal in 0.3.32)

---

**Which version of LM Studio?**
LM Studio 0.4.28+2 (llama.cpp backend runtime 2.83.0 for both the ROCm and Vulkan engines). Observed on 0.4.28+2; the 0.4.29 release notes do not mention it.

**Which operating system?**
Windows 11 Pro, build 26300

**Hardware**
AMD RX 9070 XT (gfx1201), Ryzen 9 9900X3D, 32 GB RAM

**What is the bug?**
With default per-model load settings, LM Studio spawns its ROCm `llama-server` with `--flash-attn off`. The "Flash Attention" option does exist in the model's Advanced load settings, but its schema default is `false`, and there is no global default — it is per-model only. The same install's Vulkan runtime spawns with `--flash-attn on`.

To be clear about prior art: this behavior has been noticed publicly before. A user report on the ComputerBase forum (Nov 15, 2026, RX 9060 XT) described LM Studio turning flash attention off by default for ROCm and on for Vulkan, with the same time-to-first-token improvement when enabled, and AMD's own LM Studio playbook (https://developer.amd.com/playbooks/lmstudio-rocm-llms/) instructs ROCm users to make sure Flash Attention is set to On manually. As far as I can find, though, it has never been filed in this tracker — so I'm filing it here with measurements in the hope it can be fixed at the default level.

**Related:** #1215 — related, not a duplicate (that issue concerns saved Flash Attention settings flipping when switching engines; this one is about the ROCm backend's default itself).

**Evidence**

- LM Studio version: 0.4.28+2
- ROCm runtime package: `llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0`
- GPU driver: AMD Adrenalin 26.11.2
- OS: Windows 11 Pro, build 26300
- The one config field: `llm.load.llama.flashAttention` (per-model concrete config under `~\.lmstudio\...`; the same field the GUI's Flash Attention checkbox writes)

Spawned command line, default config (captured verbatim via process forensics during a hosted load; per-launch port and API key redacted):

```
llama-server.exe --model <Q3.gguf> --host 127.0.0.1 --port <random> --api-key <...> --verbosity 3 --no-webui --jinja --chat-template-file <...> --lazy-mode auto --ctx-size 16384 --n-gpu-layers 999999 --n-cpu-moe 0 --main-gpu 0 --tensor-split 0 --split-mode layer --ctx-checkpoints 32 --batch-size 2048 --ubatch-size 512 --threads 12 --parallel 1 --cache-type-k f16 --cache-type-v f16 --flash-attn off --kv-offload --kv-unified --load-mode mmap
```

Spawned command line after setting that one field to `true` — identical except the one flag:

```
llama-server.exe --model <Q3.gguf> --host 127.0.0.1 --port <random> --api-key <...> --verbosity 3 --no-webui --jinja --chat-template-file <...> --lazy-mode auto --ctx-size 16384 --n-gpu-layers 999999 --n-cpu-moe 0 --main-gpu 0 --tensor-split 0 --split-mode layer --ctx-checkpoints 32 --batch-size 2048 --ubatch-size 512 --threads 12 --parallel 1 --cache-type-k f16 --cache-type-v f16 --flash-attn on --kv-offload --kv-unified --load-mode mmap
```

**Measured impact**
Model: Qwen3-Coder-30B-A3B-Instruct, UD-Q3_K_XL GGUF, context 16384, full GPU offload. Timings are server-reported (llama.cpp log timing lines); the machine was verified idle (no other model loaded, GPU at idle baseline, ample free RAM) before every run.

**The headline is not just prefill: generation speed after a long prompt roughly triples — decode immediately after the 3,652-token prefill goes from 43–44 tok/s to 129.0 tok/s — and the loaded model's GPU shared-memory residency falls from 2,859 MB to 198 MB.** With flash attention off, the spill into shared memory is what drags decode down after any deep prompt, so ordinary long-context use is affected, not only prompt processing.

| Measure | FA off (default) | FA on (single config field) |
|---|---|---|
| Decode immediately after the long prompt | 43–44 tok/s | 129.0 tok/s |
| GPU shared-memory residency while loaded | 2,859 MB | 198 MB |
| Hosted prefill, 3,652-token prompt | 403–420 tok/s (four loads) | 3,310 / 3,343 tok/s (two arms); 3,983.6 tok/s in a later applied verification run |

Setting the single per-model field `llm.load.llama.flashAttention: true` — the same field the GUI checkbox writes — flips the spawn to `--flash-attn on` and recovers the performance, with every other spawned flag unchanged. As a control, the same model hosted on LM Studio's Vulkan runtime (which spawns with flash attention on) prefills the same prompt at 2,116 tok/s. Standalone llama.cpp on the same machine also defaults flash attention sensibly and does not show this behavior.

**To Reproduce**
1. On a Windows machine with a ROCm-supported AMD GPU, use a fresh/default per-model config for a GGUF model.
2. Load the model with the ROCm backend.
3. Inspect the spawned `llama-server` command line (e.g. via Task Manager's Command line column) — it contains `--flash-attn off`.
4. Send a long prompt (a few thousand tokens) and note the prompt-processing speed in the server log.
5. Enable Flash Attention in the model's Advanced load settings, reload, and compare — the spawn now carries `--flash-attn on` and long-prompt processing is roughly 8–10x faster.

**Expected behavior**
Flash Attention should default to on for the ROCm backend, as it was made the default for CUDA in 0.3.31 ("Flash Attention is now enabled by default for CUDA engines") and extended to Vulkan and Metal in 0.3.32. ROCm appears in neither rollout. Between AMD's own playbook telling ROCm users to switch it on by hand and the forum reports of the same behavior, this looks like a default that was simply missed for ROCm rather than a deliberate choice.

Happy to provide logs or test a fix build. Thanks for looking at this.

---

## Filing notes (not part of the issue text)

- **Corrections applied per Bob's review (Nov 29, 2026):** (1) no first-report/novelty claim — the ComputerBase forum thread (Nov 15, 2026) and AMD's playbook are credited in the body; correct framing is "known to some users and to AMD's own guide, but never filed with LM Studio"; #1215 is linked in the body as related, not a duplicate. (2) Both sources credited in the body. (3) The earlier draft material about KV-cache quantization fields not changing the spawned cache type has been removed entirely (unconfirmed with the GUI's own key names).
- **Checks applied per Bob's review #15 (Nov 29, 2026):** (1) every "still unfixed in 0.4.29" claim reworded to "Observed on 0.4.28+2; the 0.4.29 release notes do not mention it" — no live 0.4.29 reproduction has been run (separate Cory decision, see the pre-posting checklist in the header). (2) The decode result (43–44 → 129.0 tok/s after a deep prefill) and shared-memory drop (2,859 → 198 MB) now lead the Measured impact section. (3) An Evidence block was added: LM Studio 0.4.28+2, runtime package `llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0`, Adrenalin driver 26.11.2, both spawned command lines verbatim from LM-ANOMALY-RESULTS.md (the after-line identical except `--flash-attn on`, per LM-FA-FIX-APPLIED-20261129.md), and the one config field; user folder redacted as `<user>`. (4) #1215 linked as related-not-duplicate; the just-before-posting tracker re-search is a filing-day checklist item in the header, together with Bob's house rule (full text to Bob for a final pass, then Cory's go, posted once). (5) The ask stays small and specific — default FA on for the ROCm backend, as for CUDA (0.3.31) and Vulkan/Metal (0.3.32); no other changes proposed.
- Numbers are from LM-ANOMALY-RESULTS.md and LM-FA-FIX-APPLIED-20261129.md (this machine, Nov 29, 2026).
- Evidence files: ~/workspace/goals/moe-expert-placement-test/files/EXTENSION-E7-FILING-SWEEP.md, LM-ANOMALY-RESULTS.md, LM-FA-FIX-APPLIED-20261129.md.
