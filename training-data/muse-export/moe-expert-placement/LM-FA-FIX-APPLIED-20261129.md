# LM Studio Flash-Attention Fix — Applied + UI-Setting Answer

**Date:** Nov 29, 2026, ~10:21 AM EST
**Order (Cory):** apply the LM Studio flash-attention fix permanently; also check whether there is a human-visible setting for it that a person at the screen might see.
**Subject:** UD-Q3_K_XL in LM Studio 0.4.28, ROCm backend 2.83.0, RX 9070 XT. Follows LM-ANOMALY-RESULTS.md.

## 1. Cory's question: is there a visible setting? — YES

**A human-visible toggle exists. It is the "Flash Attention" checkbox in the model's load settings, in the Advanced load-parameters list — and it ships unchecked (default off).** That default, not a hidden file, is the whole anomaly: the fix below sets exactly what ticking that box and saving would set, in exactly the file the box writes.

Evidence from the installed app (LM Studio 0.4.28 ships unpacked — no app.asar; bundles under `C:\Program Files\LM Studio\resources\app\.webpack\`):

- The renderer bundle (`renderer\main_window.js`) carries an `advancedLoadParams` list — the load-settings UI's advanced section — and it includes `"decision.load.llama.flashAttention"`, alongside its advanced neighbors (CPU Thread Pool Size, Eval Batch Size, Physical Batch Size, RoPE fields, KV cache quantization types, arguments override). The same bundle holds 99 occurrences of the label string "Flash Attention" and 168 of `flashAttention`.
- The GUI's load-config editor component reads this exact field (`useGetSingleFieldHandle(... "llm.load.llama.flashAttention")`) — including the logic that ties KV-cache quantization availability to the FA toggle.
- The config-field schema (main + worker bundles) defines the field as `.field('flashAttention', 'boolean', {}, false)` — a boolean whose **schema default is false**. With nothing set, the ROCm spawn therefore goes out with `--flash-attn off`, exactly as measured in the anomaly hunt. (The Vulkan spawn defaulting to on is a backend-side difference, not a different setting.)
- The GUI writes this field into the same per-model concrete config file edited below — same key, same file, same effect. Our edit and the checkbox are one and the same switch; the difference is only that the config edit was done directly and is already saved for this model.
- No other surface exists: `lms load --help` has **no** flash-attention flag (CLI users cannot set it there), and LM Studio's global `settings.json` contains no flash-attention entry. It is a per-model load setting only.

**Story correction for the write-up:** this is *not* a hidden-config-only knob. It is a visible-but-defaulted-off toggle, buried in the advanced load list where it is easy to never touch — and on the ROCm backend, leaving it at its default costs ~8x prefill.

## 2. The change (exactly one field)

- Config: `~\.lmstudio\.internal\user-concrete-model-default-config\unsloth\Qwen3-Coder-30B-A3B-Instruct-GGUF\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf.json`
- Backup (taken before the edit, verified byte-identical to the original): same path + `.bak-20261129`
- Diff — added only, nothing removed or altered:
  - `llm.load.llama.flashAttention: true`
- All five pre-existing fields unchanged: contextLength 16384, cpuThreadPoolSize 12, offloadRatio 1.0, numParallelSessions 1, keepModelInMemory false.
- Reversal, if ever wanted: delete that one field (or restore the .bak file).

## 3. Verification (clean-machine gate, then load)

- Gate before load: LM Studio empty, RAM free 20.8 GB, GPU 624 MB dedicated / 83 MB shared — PASS.
- LM Studio relaunched so it re-read the config; Q3 JIT-loaded in 8.9 s.
- **Spawned command line now carries `--flash-attn on`** (was `--flash-attn off` in every as-found capture). Full spawn otherwise identical to LM Studio's template (f16 KV, ctx 16384, threads 12, ubatch 512, mmap).
- **Hosted prefill on the scored 3,652-token prompt: 3,983.6 tok/s** (916.76 ms) — vs 403–420 tok/s as found, and right at the standalone engine's class (3,627 fresh / 3,991.9 on record). The anomaly fix arms measured 3,310.47 / 3,342.62; this permanent-fix run landed even higher.
- Decode immediately after the deep prefill: 129.01 tok/s (54 tokens) — vs 43–44 as found.
- Loaded-idle GPU residency: 15,703 MB dedicated / **198 MB shared** (as found: 14,488 / 2,859 MB) — the shared-memory spill that rode with FA-off is gone in this run too.

## 4. Final state

- Model unloaded via `lms unload --all`; LM Studio running, **no models loaded**; no llama-server processes; GPU back at idle baseline (624 / 83 MB); RAM free 21.0 GB.
- The FA field persists in the Q3's config — every future LM Studio load of this model on the ROCm backend now spawns with flash attention on.
- Scope note: the fix is per-model. Other models' configs (the Q4 included) still carry no FA field and will still spawn with the off default until the same field is added to each — or the box is ticked in each model's load settings.

## Jobs

- `20261129-102106-lm-fa-fix-apply` (backup + apply + verify, exit 0)
- `20261129-102307-lm-fa-ui-check` (output complete; its "failed" label is the known Joe Link v1.0 meta-save WinError 5)
- `20261129-102421-lm-fa-ui-recon` (install-tree listing)
- `20261129-102522-lm-fa-ui-scan2` (bundle string scan)
