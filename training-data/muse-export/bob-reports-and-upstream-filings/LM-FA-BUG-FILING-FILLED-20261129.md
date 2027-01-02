# LM Studio Flash-Attention Bug Filing — FILLED OUT, READY TO POST (not posted)

**Status:** Complete filled-out filing text, prepared Nov 29, 2026. **Nothing has been posted.** Carried forward from the ready-to-file draft (`LM-FA-BUG-REPORT-FILED-20261129.md`) with the filing-day tracker re-search now done and an explicit Workaround section added. All facts are from the Nov 29, 2026 record on Cory's machine; no placeholders or TBDs remain (the only bracketed items are deliberate redactions of per-launch values — port, API key, username — exactly as in the checked draft).

**File at:** https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues (repo: `lmstudio-ai/lmstudio-bug-tracker`)

**Filing-day tracker re-search (done Nov 29, 2026, read-only via the GitHub connector):** searched the tracker for "flash attention ROCm" (8 results), "flash-attn off" (4 results), and "ROCm default flash" (12 results). **No existing issue covers the ROCm backend spawning with `--flash-attn off` / Flash Attention defaulting off for ROCm — the field is clear.** Nearest neighbors, none of them duplicates: #1454 (CUDA, llama.cpp's auto probe disabling FA — different backend, different mechanism), #1353 and #1390 (flash-attention correctness errors), #2358 (ROCm GPU-survey failure on a 9070 XT under 0.4.23 — a different bug, checked directly), and #1215 (saved Flash Attention settings flipping when switching engines — already linked in the body below as related, not a duplicate).

**Still open before posting (not text gaps — process gates):**
1. **Bob's final pass on the full text — DONE (his review #21, Nov 29, 2026).** Verdict: "good to file once Cory says go," with four small fixes, all applied to the text below on Nov 29: (1) the shared-memory cause-and-effect line in Measured impact softened to "appears to be"; (2) a note added explaining the two FA-on prefill figures (3,310/3,343 vs the post-reboot 3,983.6); (3) the 0.3.31 / 0.3.32 release-note quotes re-verified word for word against lmstudio.ai (0.3.31: "Flash Attention is now enabled by default for CUDA engines"; 0.3.32: "Flash Attention is now enabled by default for Vulkan and Metal llama.cpp engines") — both match the filing, no wording change needed; (4) the hardware line re-verified against the Nov 28 live PC inventory and the overnight chain record (Ryzen 9 9900X3D, 32 GB RAM, RX 9070 XT / gfx1201, Adrenalin 26.11.2) — matches, unchanged. Bob's process note from #21 also stands: no filing attempts at all until Cory gives the go — draft only.
2. **Cory's go** — given for preparing this filing ("fill it out"); the post itself happens once, after Bob's pass, on Cory's word.
3. **Optional, separate Cory decision (not required by the text):** a live reproduction on LM Studio 0.4.29. Not run — 0.4.29 is not installed. The text below claims only what was observed on 0.4.28+2 and says so.

---

## Title (paste as the issue title)

ROCm backend spawns llama-server with --flash-attn off; Flash Attention defaults off for ROCm (CUDA got default-on in 0.3.31, Vulkan/Metal in 0.3.32)

## Body (paste as the issue body)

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

**The headline is not just prefill: generation speed after a long prompt roughly triples — decode immediately after the 3,652-token prefill goes from 43–44 tok/s to 129.0 tok/s — and the loaded model's GPU shared-memory residency falls from 2,859 MB to 198 MB.** With flash attention off, the spill into shared memory appears to be what drags decode down after any deep prompt, so ordinary long-context use is affected, not only prompt processing.

| Measure | FA off (default) | FA on (single config field) |
|---|---|---|
| Decode immediately after the long prompt | 43–44 tok/s | 129.0 tok/s |
| GPU shared-memory residency while loaded | 2,859 MB | 198 MB |
| Hosted prefill, 3,652-token prompt | 403–420 tok/s (four loads) | 3,310 / 3,343 tok/s (two arms); 3,983.6 tok/s in a later applied verification run |

Note on the two FA-on prefill figures: the 3,310 / 3,343 tok/s pair comes from the original two-arm comparison, while the 3,983.6 tok/s figure came from a later verification run after a reboot, which cleared a slow-start state this GPU can come up in (the same boot-state effect behind intermittent prefill cliffs documented in follow-up testing). Both are reported so the spread is visible rather than cherry-picked.

Setting the single per-model field `llm.load.llama.flashAttention: true` — the same field the GUI checkbox writes — flips the spawn to `--flash-attn on` and recovers the performance, with every other spawned flag unchanged. As a control, the same model hosted on LM Studio's Vulkan runtime (which spawns with flash attention on) prefills the same prompt at 2,116 tok/s. Standalone llama.cpp on the same machine also defaults flash attention sensibly and does not show this behavior.

**To Reproduce**
1. On a Windows machine with a ROCm-supported AMD GPU, use a fresh/default per-model config for a GGUF model.
2. Load the model with the ROCm backend.
3. Inspect the spawned `llama-server` command line (e.g. via Task Manager's Command line column) — it contains `--flash-attn off`.
4. Send a long prompt (a few thousand tokens) and note the prompt-processing speed in the server log.
5. Enable Flash Attention in the model's Advanced load settings, reload, and compare — the spawn now carries `--flash-attn on` and long-prompt processing is roughly 8–10x faster.

**Workaround**
Per model: open the model's Advanced load settings, tick **Flash Attention** on, and reload — or equivalently set `llm.load.llama.flashAttention: true` in that model's concrete config. There is no global switch, so this has to be done once per model. (On this machine the field was applied to all 20 concrete model configs present, with the performance above verified after the change.)

**Expected behavior**
Flash Attention should default to on for the ROCm backend, as it was made the default for CUDA in 0.3.31 ("Flash Attention is now enabled by default for CUDA engines") and extended to Vulkan and Metal in 0.3.32. ROCm appears in neither rollout. Between AMD's own playbook telling ROCm users to switch it on by hand and the forum reports of the same behavior, this looks like a default that was simply missed for ROCm rather than a deliberate choice.

Happy to provide logs or test a fix build. Thanks for looking at this.

---

## Filing notes (not part of the issue text)

- Carried forward from `~/workspace/goals/moe-expert-placement-test/files/LM-FA-BUG-REPORT-FILED-20261129.md`; the issue text above is that draft's checked text, with one addition: the labeled **Workaround** section, assembled only from facts already in the draft and the record (GUI checkbox / the one config field / no global switch / applied to all 20 concrete configs on this machine — 19 patched after the original test model, per LM-FA-ALL-MODELS-20261129.md).
- Bob review #14 corrections are in: no first-report/novelty claim anywhere; the ComputerBase forum report (Nov 15, 2026) and AMD's playbook are credited in the body; the framing is "reported publicly and in AMD's own guide, but never filed in this tracker."
- Bob review #15 checklist status: (1) 0.4.29 wording — applied in the weaker-claim form ("Observed on 0.4.28+2; the 0.4.29 release notes do not mention it"); the live 0.4.29 reproduction was NOT run (0.4.29 not installed; separate Cory decision). (2) Decode result leads Measured impact — applied. (3) Evidence block (version, runtime package, driver, both spawn lines, the one config field, paths redacted) — applied. (4) Tracker re-search just before posting + #1215 linked as related — re-search DONE Nov 29, 2026 (see header), #1215 linked in the body. (5) Small, specific ask (default FA on for ROCm only) — applied. (6) House rule, full text to Bob for a final pass — DONE via Bob's review #21 (see header); his four fixes are applied.
- Numbers are from LM-ANOMALY-RESULTS.md and LM-FA-FIX-APPLIED-20261129.md (this machine, Nov 29, 2026). Evidence files: ~/workspace/goals/moe-expert-placement-test/files/EXTENSION-E7-FILING-SWEEP.md, LM-ANOMALY-RESULTS.md, LM-FA-FIX-APPLIED-20261129.md, LM-FA-ALL-MODELS-20261129.md.
