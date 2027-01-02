# Extension E7 — Filing-Readiness Sweep (Mechanism-Level Follow-Up)

**Date:** Nov 29, 2026 (~4:55–5:15 AM EST, overnight chain)
**Order:** go one level deeper than the earlier sweep
(GITHUB-ISSUE-SWEEP-20261129.md, which searched
*symptoms*) on three questions that arose after it.
**Method:** web research only — GitHub trackers
(lmstudio-ai/lmstudio-bug-tracker, lmstudio-ai/
lmstudio-js, ggml-org/llama.cpp, lemonade-sdk),
LM Studio's official changelog/blog, AMD's LM Studio
playbook, and independent measurement write-ups, all
read live Nov 29, 2026. Nothing posted anywhere;
Cory's PC untouched.

---

## Q1. LM Studio flash-attention default — is the mechanism reported? Is 0.4.29 a fix?

**Our finding** (LM-ANOMALY-RESULTS.md): LM Studio
0.4.28's ROCm backend spawn passes `--flash-attn off`;
hosted prefill of a 3,652-token prompt runs ~410
tok/s vs 3,627 standalone (`-fa 1`). Setting the one
concrete-config field `llm.load.llama.flashAttention:
true` flips the spawn to `--flash-attn on` and
recovers hosted prefill to 3,310–3,343 tok/s. The
same app's Vulkan spawn carries `--flash-attn on`.

**The mechanism's documentary trail exists — in LM
Studio's own release notes, and it skips ROCm:**

- LM Studio 0.3.31's official release notes state:
  "Flash Attention is now enabled by default for
  **CUDA** engines" (Build 7 repeats it verbatim).
  CUDA only — no other backend named.
  https://lmstudio.ai/blog/lmstudio-v0.3.31
- The FA-on default was extended to **Vulkan and
  Metal** in 0.3.32 — the AI Wiki's LM Studio history
  records "Flash Attention was enabled by default for
  Vulkan and Metal backends in version 0.3.32" and
  summarizes 0.3.31–32 as "Flash Attention enabled by
  default for CUDA, Vulkan, and Metal."
  https://aiwiki.ai/wiki/lmstudio
  An independent settings guide states the same
  rollout: "As of v0.3.31, it's enabled by default
  for CUDA, and since v0.3.32 for Vulkan and Metal."
  **ROCm appears in neither announcement.**
  https://insiderllm.com/guides/lm-studio-tips-and-tricks/
- Independent spawn-line corroboration: a teardown of
  LM Studio's headless daemon (llmster, Nov 18, 2026)
  captured the spawned `llama-server` command line
  containing `--flash-attn off` — the off state is
  what LM Studio's spawn template emits when the
  per-model config doesn't say otherwise.
  https://www.bigiron.cc/guides/lm-studio-headless-on-a-linux-server
- The field itself is public, documented API:
  `flashAttention` in the TypeScript SDK's
  LLMLoadModelConfig and `flash_attention` in the
  REST load endpoint — so the knob Cory's fix uses
  is a supported surface, not a hack.
  https://lmstudio.ai/docs/typescript/api-reference/llm-load-model-config
  https://lmstudio.ai/docs/developer/rest/load
- AMD's own LM Studio playbook instructs ROCm users
  to "Make sure `GPU Offload` is set to maximum and
  `Flash Attention` is On" — i.e. the platform vendor
  treats FA-on as something the ROCm user must verify
  by hand, not a default they can assume.
  https://developer.amd.com/playbooks/lmstudio-rocm-llms/

**Duplicate check:** mechanism-specific searches
across lmstudio-bug-tracker, lmstudio-js, and
llama.cpp (flash-attn off / flashAttention /
attention settings + ROCm / AMD / prefill) surfaced
**no issue, PR, or discussion naming this
mechanism** — nobody has connected "ROCm spawn
defaults FA off" to the prefill cost anywhere we
can find. The earlier sweep's symptom-level
near-misses stand as the nearest reports and none
of them names attention settings: #1229 (NVIDIA
progress crawl), #566 (whole-model shared-memory
loading, 0.3.14), #1642 (session-cache degradation),
#2320/#2074 (re-prefill accounting).
https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1229
https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/566
https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1642

**0.4.29 check:** the full 0.4.29 changelog
(Nov 25, 2026, Builds 1–2) was read end to end.
Its complete contents: Model Search as a page +
sidebar filters, a redesigned LM Link page,
per-model engine and version overrides in Load
settings, [Mac] Splash support, and Inkling
reasoning/tool-call parsing. **No flash-attention,
ROCm, backend-default, or prefill item appears.**
https://lmstudio.ai/changelog/lmstudio/lmstudio-v0.4.29
One honesty caveat: the ROCm backend is a
separately versioned runtime package (2.83.0 on our
box), and the app changelog is not an exhaustive
runtime changelog — so the supportable claim is
"no fix in 0.4.29's published notes," not "proven
unfixed in 0.4.29." A one-minute spawn-line
re-check after a 0.4.29 install would settle it.

**Q1 VERDICT: NOVEL — no duplicate found anywhere; a filing from Cory would be the first report of this mechanism, and 0.4.29's published changelog contains no fix for it.**

---

## Q2. Lemonade depth behavior — state-dependent decode collapse: reported?

**Our finding** (DEPTH-AND-TENSORS-RESULTS.md):
Lemonade's ROCm b1391 in a *fresh* process degrades
smoothly with depth (tg128 172.90 / 136.07 / 115.60 /
86.54 at 0 / 8K / 16K / 32K). But under Batch 2's
combined protocol — the same process first doing
heavy prefill work, its dedicated GPU memory peaking
at 15,630 MB before the depth test — tg128 at 8K
collapsed to 67.88, and reproduced at 69.75. The
trigger is in-process memory state left by prior
large work, not depth alone: a serving-shaped
hazard, since a long-lived server lives in exactly
that state.

**Searches** across lemonade-sdk/llamacpp-rocm
issues, ggml-org/llama.cpp issues (HIP/ROCm decode
degradation, buffer growth across requests,
gfx1201 long-context), and the wider web found
**no report of this shape** — nothing describing
decode-at-depth collapsing only after the same
process has served large prompts. Nearest items,
all different mechanisms:

- **lemonade-sdk/llamacpp-rocm #155** — prompt
  *processing* dropped ~1200 → ~400 t/s between
  builds B1356 and B1357 on a 9070 XT, in fresh
  llama-bench processes, FA and batch settings
  identical. A build-over-build prefill regression;
  no in-process state dependence, no decode claim.
  https://github.com/lemonade-sdk/llamacpp-rocm/issues/155
- **Framework Community thread** (Strix Halo,
  Linux): a commenter notes rocWMMA "currently
  causes very quick performance degradation on
  large contexts" — that is the already-known
  rocWMMA FA depth regression from the earlier
  sweep's Finding 6 (fixed upstream by PR #28102,
  which our builds already carry), and it is
  within-run context growth on Linux, not
  cross-request state on Windows.
  https://community.frame.work/t/oss-gpt-120b-large-context-stalls-during-llama-cpp-checkpoints/77029/1
- **Windows WDDM spill reports** (forum thread;
  secondary write-up of a GitHub discussion):
  decode collapsing from ~20–25 to ~3–5 t/s after
  hours of uptime or under concurrent-app VRAM
  pressure on Windows, attributed to the driver
  pushing a resident model toward shared memory.
  The family resemblance is real — Windows memory
  management turning into a tg collapse — but the
  trigger is external pressure/hours, mostly
  NVIDIA/Vulkan, not a HIP process's own prior
  allocations over minutes. Weak sourcing; recorded
  as nearest-neighbor only, not a match.
  https://vibingtalk.com/index.php?threads/anyone-experienced-this-before.1883022/
  https://www.thenextgentechinsider.com/pulse/llamacpp-vram-priority-settings-maximize-local-llm-performance-amid-concurrent-workloads

**Q2 VERDICT: UNREPORTED — no upstream report matches the state-dependent decode-at-depth collapse on the Lemonade/HIP Windows build; the nearest items are a build-over-build prefill regression (#155) and the already-fixed rocWMMA depth issue.**

---

## Q3. ngram-mod on MoE — how do our numbers sit against what's public?

**Our finding** (BATCH2-RESULTS.md,
EXTENSION-E2-RESULTS.md): `--spec-type ngram-mod`
on Qwen3-Coder-30B-A3B (MoE), whole-file
rename-and-return rewrites of ~1,597-token code
files, temp 0: **2.15–2.17×** on official Vulkan
b12843 (180 → ~390 tok/s) and **2.44–2.46×** on
Lemonade ROCm (154 → ~378 tok/s), draft acceptance
**72–74%**, acceptance counts token-identical
across builds; ordinary chat control 0.99–1.00×.

**Public comparators:**

- **bigiron.cc (CPU, Qwen3-8B Q4, dense):** the
  closest workload match — file-edit tasks.
  ngram-mod generation multipliers: rename a
  function in a 160-line Python file 5.84 → 23.11
  t/s (**~3.96×**), nginx config edit **~3.1×**,
  README typo fix **~2.4×**; fresh writing ~1.0× —
  the same flat-on-fresh signature as our chat
  control. CPU verification is cheap relative to
  CPU decode, which inflates the multiplier
  headroom vs any GPU setup.
  https://www.bigiron.cc/guides/prompt-lookup-decoding-on-a-cpu-measured-for-code-edits
- **njannasch.dev (RTX 5060 Ti, Qwen3.6-27B
  DENSE):** the only GPU ngram-mod measurement
  found — repetitive code tasks gained just
  **+17–20%** (31 → 34 t/s); creative prompts no
  change. The author explicitly did **not** test
  ngram-mod on the MoE sibling ("not tested" in
  his table) — so no public GPU MoE comparator
  exists in this write-up or, per our searches,
  anywhere else.
  https://njannasch.dev/blog/speculative-decoding-qwen-27b-dense-5060ti/
- **DGX Spark deep-dive (Inkling 2 Mini):**
  llama.cpp's n-gram drafting "reaches 77–98
  tokens/s when the answer repeats the prompt
  (code edits) and costs 3% on prose" — absolute
  rates only; no multiplier or acceptance figure
  to compare against.
  https://parc.yolo.scapegoat.dev/note/projects/2026/11/22/project-report-inkling-2-mini-on-one-dgx-spark-every-inference-method-measured-files-runtimes-speculation-and-batching-a-technical-deep-dive
- **Upstream's own guidance anticipates the MoE
  difference:** llama.cpp's speculative-decoding
  docs, in the ngram-mod sample usage, note
  "**MoEs require long drafts**" (ngram-mod
  defaults there: size-n 24, draft 48–64) — the
  long-draft regime is exactly where a 72–74%
  acceptance converts into a >2× multiplier.
  ngram-mod itself landed in ggml-org/llama.cpp
  PR #19164.
  https://github.com/ggml-org/llama.cpp/blob/master/docs/speculative.md
  https://github.com/ggml-org/llama.cpp/pull/19164
- **Acceptance-rate yardstick:** no public
  ngram-mod acceptance percentage was found to
  compare directly. The general speculative-
  decoding guidance in a 2026 roundup puts the
  worth-it threshold at "draft acceptance rate
  above roughly 60–70%" — our 72–74% clears the
  top of that band.
  https://openclawdc.com/blog/speculative-decoding-local-llm-worth-it/

**Reading:** our multiplier sits *inside* the
public edit-task band — below bigiron's CPU-dense
2.4–4.0× (where verification is nearly free) and
far above the only GPU figure, the dense model's
+20% (where every verification pass pays full
dense decode). That ordering is mechanistically
coherent: an MoE verifies a long draft while only
touching ~3B active parameters, so accepted long
drafts are worth more — which is also why
upstream's docs single MoEs out for long drafts.
On acceptance, there is simply no published
ngram-mod number to trail or beat.

**Q3 VERDICT: MATCHES-AND-EXTENDS — our 2.15–2.46× sits within the public edit-task band (2.4–4.0× CPU dense; +20% GPU dense), no public ngram-mod-on-MoE multiplier or acceptance rate exists to compare against, and our 72–74% acceptance clears the public ~60–70% worth-it threshold — tonight's MoE figures appear to be the first published ones.**

---

## Bottom line for filing decisions

1. **Q1 is file-ready and novel at the mechanism
   level**, with LM Studio's own 0.3.31/0.3.32
   notes documenting the per-backend FA-default
   rollout that skipped ROCm. 0.4.29's notes show
   no fix (runtime-package caveat noted above).
2. **Q2 is a second unreported data point** —
   state-dependent, serving-shaped, and
   reproducible on this box (67.88 / 69.75 in two
   runs of the combined protocol).
3. **Q3 needs no filing** — it's a measurement,
   not a bug — but it is, as far as we can find,
   the first published ngram-mod-on-MoE data
   point, and it agrees with upstream's own
   long-draft guidance for MoEs.
