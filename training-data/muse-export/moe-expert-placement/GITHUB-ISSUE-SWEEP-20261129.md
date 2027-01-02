# GitHub Issue Sweep — Nov 28–29 RDNA4 Findings vs Upstream

**Date:** Nov 29, 2026 (~1:20 AM EST)
**Order (Cory):** for each of our Nov 28–29 findings, find out
whether other people have hit the same thing and the state of
any upstream fix. Read-only research; nothing posted anywhere.
**Method:** every issue/PR below was read live via the GitHub
connector on Nov 29, 2026 (bodies + comments), not taken from
Bob's citations. Where Bob's list
(`rdna4_30_ideas_13_cckw.md`) or our own local reports cited
an item, its CURRENT status was verified independently; stale
citations are flagged as such.

**Our rig, for reference:** RX 9070 XT (gfx1201), Windows 11
Pro build 26300, Adrenalin 26.11.2 / Vulkan driverVersion
2.0.416, LM Studio ROCm backend 2.83.0 (llama.cpp commit
33aeb17, vendor package `win-llama-rocm-vendor-v6`), official
Vulkan build b12843, subject model Qwen3-Coder-30B-A3B
UD-Q3_K_XL.

---

## 1. LM Studio's ROCm package ships libhipblaslt.dll with NO hipblaslt/library tree

**Our finding** (ROCBLASLT-FALLBACK-RESULTS.md): the vendor
package contains `rocblas\library\` fully populated (881
Tensile files incl. the gfx1201 lazy index) but **no
`hipblaslt\` subdirectory at all**, so every run logs

```
rocblaslt error: Cannot read "TensileLibrary_lazy_gfx1201.dat"
rocblaslt error: Could not load "TensileLibrary_lazy_gfx1201.dat"
```

Speed is provably unlinked to the error on this box (clean
rerun: 143 tok/s decode / 3,991.9 prefill with the error in
the log). No fix is possible with on-machine files: the only
gfx1201 hipBLASLt data present (torch's ROCm 10.3 set) is
rejected by the vendor's ROCm 7.x-generation DLL.

**Verdict: MATCH — exact, and still unfixed upstream.**

- **lmstudio-ai/lmstudio-bug-tracker #1163** — "ROCm is
  unable to load TensileLibrary_lazy_gfx1201.dat - falls
  back to tensil."
  https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1163
  **OPEN.** Filed 2025-10-28 (LM Studio 0.3.30, Windows 11,
  RX 9070 XT, vendor **v5** package); 9 comments, last
  activity 2026-06-25. The error strings in the report are
  byte-identical to ours, including the path shape
  `...vendor\win-llama-rocm-vendor-v5\bin\/hipblaslt/library/`.
  Bob's citation of this issue is **verified accurate**.
  - chreds (2026-03-28): "As of 0.4.8 with the rocm 2.83.0
    runtime it's still the same thing." — i.e. the exact
    backend version on our box, still broken.
  - monk-insane (2026-06-25, also a 9070 XT): "In my case
    the hipblaslt/library/ directory did not exist at
    all." Same forensic result as ours. His workaround:
    "Disabled HIPBLASLT in ENV in the meantime" — the same
    `ROCBLAS_USE_HIPBLASLT=0` switch our Batch 1 tested.
  - No maintainer response and **no fix version** anywhere
    in the thread. Our box runs vendor **v6** and the
    omission persists across both package generations.
- **Same genus, other packages:**
  - Ollama #12908 — https://github.com/ollama/ollama/issues/12908
    **CLOSED.** RX 9070 XT, identical error strings; their
    container image also shipped the rocblas tree but not
    the hipblaslt one. (Cited in our local report; verified.)
  - ROCm/ROCm #6203 — https://github.com/ROCm/ROCm/issues/6203
    **CLOSED** (no-repro; see below). AMD's harkgill-amd on
    the missing folder: "this'll be resolved with
    https://github.com/ollama/ollama/pull/14979" — an
    Ollama-side packaging fix. No equivalent fix exists
    for LM Studio's package.
  - lmstudio-bug-tracker #1269 —
    https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1269
    **OPEN.** The mirror-image bug on gfx1151/Linux: the
    backend "declares support for platform gfx1151 in the
    manifest, but the data files for it are not included
    in the vendor directory." LM Studio's vendor packages
    shipping incomplete per-arch data files is a pattern,
    not a one-off.
  - Unsloth PR #5301 documents the same omission class in
    llama.cpp Windows prebuilts (rocblas.dll bundled, its
    Tensile files not). Cited in our local report; the
    pattern is corroborated by all of the above.

**Upstream fix we haven't picked up: NONE EXISTS for LM
Studio.** The issue has been open 13 months with no
maintainer engagement. The only lever is the env var, and
our Batch 1 measured it as cosmetic on this box (error
gone; prefill 403.29 → 412.94 tok/s, inside noise). One
contrast worth noting: in ROCm #6203 (Linux/Ollama, full
ROCm install) the reporter saw a *massive* prefill hit
around hipBLASLt and the `=0` switch in his title — before
the slowdown vanished on its own and the issue closed
unreproduced (a later commenter attributes his phantom
slowdown to the Finding-5 lottery). The env var's effect
is stack-dependent; on our stack it is a log-silencer.

---

## 2. LM Studio-hosted serving ~10× slower at prefill than the same engine standalone

**Our finding** (BATCH1-RESULTS.md, item 4): through LM
Studio, a 3,652-token prompt prefills at **403–413 tok/s in
both arms** (with and without `ROCBLAS_USE_HIPBLASLT=0`),
vs **3,991.9 tok/s** for the *same vendor engine* run
standalone on the same prompt. The visible correlate: the
LM-hosted loaded state sits at **~2.8 GB GPU shared-memory
residency** vs **180 MB** standalone. Mechanism not
isolated; no root cause claimed locally.

**Verdict: NO MATCH — no upstream report describes this.**

Searches run across lmstudio-bug-tracker (slow prefill /
prompt processing / ROCm slow / shared GPU memory / AMD
prompt processing) and ggml-org/llama.cpp, plus web.
Nearest partials, none of them our mechanism:

- **#1229** "slow Prompt processing progress" — **OPEN**,
  42 comments. But it's an NVIDIA rig (2× RTX 3090, CUDA
  backend), a progress-reporting crawl, not a
  hosted-vs-standalone A/B.
  https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1229
- **#566** "LM studio is only using shared memory (size
  8gb) and not dedicated memory size (16gb)" — **OPEN**
  but old (LM Studio 0.3.14, Windows 10, Mar 2025):
  models loading *entirely* into shared memory at ~5.7
  tok/s. Ours is different: dedicated residency is normal
  (~14.4 GB) with ~2.8 GB shared *alongside*, and decode
  is full-speed; only hosted prefill collapses.
  https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/566
- **#1642** — **OPEN.** "Local models have their input
  token processing drop like a stone as the cache gets
  filled over time… overflowing into ram." Session-cache
  growth over time; ours reproduces on a fresh load with
  a single prompt.
  https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/1642
- **#2320** (parallel requests invalidate each other's KV
  → full re-prefill) and **#2074** (Responses API chaining
  re-prefills a growing context) — both **OPEN**, both
  re-prefill *accounting* bugs, not engine-throughput
  gaps. Our measurement is a single first send scored
  from the server log; the second send returned from
  prompt cache in 0.4 s, so caching was working.

**Upstream fix we haven't picked up: NONE — there is
nothing upstream to pick up.** As of this sweep, the
Batch 1 item-4 result (identical engine, identical flags,
~10× hosted prefill penalty on Windows/ROCm, correlated
with ~2.8 GB shared residency) appears to be an
**unreported data point**. If it is ever filed, it would
be the first report of its specific form.

---

## 3. gfx1201: ROCm decode slower than Vulkan at matched measurement (143.72 vs 194.44)

**Our finding** (VULKAN-VS-ROCM-MATCHED-RESULTS.md): same
prompts, same flags, same server-side timing, one session,
clean-machine gate both sides: ROCm vendor server
**143.72 tok/s**, official Vulkan b12843 server
**194.44 tok/s** — a real ~35% backend gap; the measuring
tool explains only ~6 tok/s of it. (Reverse at long-prompt
prefill: ROCm 3,991.9 vs Vulkan bench 2,830.81.)

**Verdict: NO MATCH for the exact matched-decode-gap
report; MATCH for the pattern.**

- No issue in ggml-org/llama.cpp or the LM Studio tracker
  reports a matched ROCm-vs-Vulkan *decode* gap for a
  Qwen3 MoE on gfx1201. The gap, as we measured it, is not
  filed anywhere.
- Pattern corroboration, same direction and shape:
  - **lmstudio-bug-tracker #574** (9070/9070 XT support
    thread, **CLOSED** as support delivered): a 9070 XT
    user benchmarked inside LM Studio — Vulkan ~132 vs
    ROCm ~110 tok/s ("beta ROCm is only about ~0.84% of
    Vulkan's speed" [sic, ratio ≈ 0.84×]) — and noted the
    same prefill crossover we found: "When loading large
    context… ROCM will have substantial speed up over
    vulkan in prompt processing."
    https://github.com/lmstudio-ai/lmstudio-bug-tracker/issues/574
  - **erstmalreden/qwen3.8-27b-ryzen-ai-max-395-benchmarks**
    (independent benchmark repo, gfx1151 Strix Halo):
    "Direct llama.cpp b10436 with Vulkan: 16.68 tok/s —
    LM Studio 0.4.21 with ROCm runtime 2.28.2: 12.04
    tok/s. The direct Vulkan server was about 37% faster
    than LM Studio/ROCm in this test." Different hardware
    and it conflates hosting with backend, but the ~37%
    magnitude lands on top of our matched 35%.
    https://github.com/erstmalreden/qwen3.8-27b-ryzen-ai-max-395-benchmarks
- **Citation caution — PrismML #49 is retracted by its
  own author.** Our ROCBLASLT report cited
  prismml-eng/llama.cpp #49 ("HIP/ROCm Q2_0 ~13× slower
  than Vulkan") as independent evidence of immature
  gfx1201 ROCm GEMM performance. The reporter's follow-up
  comment (2026-07-01) overturns it: on mainline HEAD,
  "Mainline HIP… pp512 4019 / tg 56" vs "Mainline Vulkan
  2865 / 58" — **HIP beat Vulkan**; the 13× was the
  fork's >200-commits-stale base. Issue **CLOSED**
  2026-07-20. Our matched gap stands on our own
  measurement only; the PrismML corroboration should not
  be cited again.
  https://github.com/prismml-eng/llama.cpp/issues/49
- **Does anything upstream address RDNA4 decode?** The
  RDNA4 GEMM work is PR #26199 (Finding 7, **merged**).
  And the verified-current ROCm build — **Lemonade
  b1391** — exists exactly as Bob cited it: build b1391,
  ROCm **10.3.0a20261128**, llama.cpp commit
  `3cadf644b73227331a55bd80b0959ca6a13fc775`, built
  2026-11-28, with a Windows gfx120X archive. It carries
  current master, including #26199 and the Finding-6 fix
  (#28102). Whether it narrows the decode gap is
  precisely what Batch 2 Arm 1 measures; nothing in any
  release note or issue *claims* it does.
  https://github.com/lemonade-sdk/llamacpp-rocm/releases
- Whether LM Studio's bundled 2.83.0 (commit 33aeb17)
  already contains #26199's RDNA4 MMQ config could not
  be confirmed from its version strings — stated as
  unverified either way.

**Upstream fix we haven't picked up: possibly the current
build itself** (Lemonade b1391 / any post-Jul-29 master
for the MMQ config) — unproven until Batch 2 Arm 1 runs.
No issue or PR promises a decode-gap fix.

---

## 4. Quantized KV cache at depth on gfx1201 (llama.cpp #27796)

**Our finding** (BATCH1-RESULTS.md, item 3; Vulkan
b12843, head-dim **128**): at depth 0, f16/f16 decodes
+6.5% over q8_0/q8_0 (212.94 vs 199.96). At 8K the three
configs **tie** (162.0–163.7). At 16K, f16 **stops
fitting** — spills to shared memory and collapses to
55.01 — while q8_0 holds 130.73. Our depth story is
**VRAM capacity**, not per-token unpack cost.

**Verdict: MATCH (the issue exists and Bob's citation is
accurate) — but it is a DIFFERENT MECHANISM from ours,
and upstream closed it as expected behavior.**

- **ggml-org/llama.cpp #27796** — "ggml-hip: quantized KV
  cache decodes slower than f16 on RDNA4 (gfx1201)…"
  https://github.com/ggml-org/llama.cpp/issues/27796
  **CLOSED** 2026-09-22 by maintainer IMbackK, whose
  entire closing comment is: **"this is expected
  behavior."** (GitHub's state_reason reads "completed";
  the substance is a dismissal — Bob's "closed as
  expected" is fair.)
  - Their effect: **HIP backend, head-dim 256** (Qwen3.6-
    27B on R9700): f16 23.44 vs q8_0 22.43 (−4%) vs q4_0
    18.56 (−21%) at d16384, deficit growing with depth.
  - Mechanism identified in-thread (The-Monk): at D=256
    batch-1 decode, **f16 KV dispatches to the TILE
    attention kernel while quantized KV dispatches to
    the VEC kernel**, and the quantized path's flat
    `nthreads_KQ_q = 2` tuning under-parallelizes it.
    That is a HIP/D=256 dispatch asymmetry — not present
    in our Vulkan/D=128 data, where resident configs tie
    at depth.
  - In-thread counterpoint (The-Monk, second data set):
    on a downstream build "q8_0 tracks f16 within ~2–3%
    at 32K — i.e. a D=256 quantized decode kernel *can*
    scale about as well as f16, which suggests this is a
    tunable property." The downstream build is the
    stew675/llama-cpp-rdna-boosts fork (its issue #188,
    also cited in Bob's #29). A tuned fork exists;
    upstream declined to take it.

**Upstream fix we haven't picked up: NONE in mainline**
(closed as expected). Nothing here changes our standing
conclusion: **q8_0 KV stays the right default at ctx
16384** — on our card the binding constraint at depth is
fit, and f16 doesn't fit past ~8–16K beside a 13.8 GB
model.

---

## 5. The gfx1201 "spawn lottery" (TheRock #9228) — our box: NO lottery

**Our finding** (BATCH1-RESULTS.md, item 2): 8 fresh
processes per backend — Vulkan tg128 199.83–200.17
(spread 0.34, **0.2%**), ROCm first-generation decode
141.27–142.24 (spread 0.98, **0.7%**) — one tight cluster
each, zero discards. Measured noise floors: ±0.2%
Vulkan bench, ±0.7% ROCm server.

**Verdict: MATCH (issue verified, Bob's citation
accurate) — OPEN, active, and Linux-only so far. Our
negative is consistent with the thread.**

- **ROCm/TheRock #9228** — "[Issue]: R9700 (gfx1201) —
  vLLM decode throughput is bimodal (~33 vs ~26 tok/s),
  fixed at process spawn and not recoverable without
  restart."
  https://github.com/ROCm/TheRock/issues/9228
  **OPEN.** Filed 2026-06-11; 28 comments; **updated
  2026-11-28** (yesterday). Every report in the thread
  is Linux: vLLM, KFD queues, amdgpu-dkms. All six
  literal "windows" hits in the thread are *time*
  windows ("10-second windows fast") — verified by
  reading all 28 comments. **There is no Windows report
  in the issue.**
  - Mechanism, per anaathan (2026-11-09): priorities
    didn't help — "That suggests the GPU's compute
    firmware (MEC) is the problem rather than the
    driver, and that's where the fix is being made.
    **Expect it in the coming weeks**… Until then, the
    workaround is to set GPU_MAX_HW_QUEUES to 2 or
    lower." (`GPU_MAX_HW_QUEUES` is a Linux KFD knob;
    Bob's list already records our own #9297 test
    showing it flat on Windows.)
  - Cross-link: a #9228 participant (taisunyoung,
    2026-06-11) posted into ROCm #6203 attributing that
    reporter's "suddenly ~2× faster after a restart,
    same config" to this lottery: "A restart re-rolls
    it."
- Our Windows negative (16/16 fresh processes in one
  cluster per backend) fits a Linux driver-stack
  phenomenon: the Windows WDDM path does not expose the
  KFD queue machinery the bug lives in.

**Upstream fix we haven't picked up: NONE APPLIES.** A
MEC firmware fix is "in progress internally" at AMD for
the Linux stack. On this Windows box there is nothing
to fix — and we now hold the measured noise floor that
proves it.

---

## 6. rocWMMA flash-attention removal regression at long context (#26220 / PR #26419)

**Our interest:** Bob's item #9 — the old rocWMMA FA
kernel beat its native replacement by up to ~2× on
long-prompt prefill at depth; if LM Studio's engine
predates the removal it might be *faster* at depth.

**Verdict: MATCH — and RESOLVED UPSTREAM, but not the
way Bob's list describes. Bob's account is stale on the
fix path.**

Timeline, all verified live:

- **PR #26046** "HIP: remove rocWMMA FlashAttention" —
  **MERGED** 2026-07-24. (Bob: correct.)
  https://github.com/ggml-org/llama.cpp/pull/26046
- **Issue #26220** "Native MMA FA kernel regresses
  prompt processing up to 2x at depth on RDNA4 (gfx1201)
  after rocWMMA removal" — filed 2026-07-28 (R9700,
  Qwen3.6-35B-A3B): pp4096 at d126976 **777.27
  (rocWMMA) vs 394.81 (native), −49.2%**. Root cause
  found in-thread: at head-dim 256 the MMA kernel never
  dispatched at all — the tile kernel ran instead.
  https://github.com/ggml-org/llama.cpp/issues/26220
- **PR #26419** "ggml-cuda: enable MMA FlashAttention
  for head dim 256 on AMD RDNA" — **CLOSED, NOT
  MERGED.** Closed 2026-11-28 (yesterday) by IMbackK:
  "this code was refactored makeing this not nesscary."
  https://github.com/ggml-org/llama.cpp/pull/26419
- **The actual fix: PR #28102** "CUDA/HIP: Flash
  Attention tuning (gfx1201)" — **MERGED 2026-09-11.**
  Issue #26220 was then **CLOSED as completed**
  2026-09-12, after reporter-side verification
  (aki1-asr): "this issue has been addressed much more
  effectively via PR #28102… the prefill performance is
  actually higher than with the rocWMMA FA revert"
  (his rerun: pp4096 1529.70 @ d0, 1352.94 @ d16384,
  1017.18 @ d65536, vs 552.93 @ d65536 on the broken
  native build).
  https://github.com/ggml-org/llama.cpp/pull/28102
- Maintainer position on restoring rocWMMA
  (JohannesGaessler, 2026-09-05): "The WMMA kernel will
  not be added back. It is fundamentally poorly designed
  and not worth the maintenance burden. If the MMA
  kernel is slower in some instances that is due to poor
  tuning."

**Where Bob's list is stale:** his #9 says "After
#26419, native was still about 12–20% slower than the
old rocWMMA kernel." #26419 never merged, and #28102
superseded the whole line a week after #26220's
verification — per the verifier, at/above the
rocWMMA-revert level under his conditions.

**Upstream fix we haven't picked up: NONE — we already
hold it.** The fix is in every llama.cpp build from
2026-09-11 onward, which includes both instruments on
this box (official b12843 and Lemonade b1391). Whether
LM Studio's bundled 2.83.0 carries it is unverified —
but it is also **irrelevant to our Finding 2**: the
hosted-prefill collapse appears on a 3,652-token prompt
at shallow depth, where the #26220 regression measured
only −5.2% (at d0). A 10× gap is not this bug.

---

## 7. Qwen3-Coder-30B-A3B MoE performance on RDNA4 specifically

**Verdict: NO MATCH — no model-specific upstream issue
exists. The RDNA4 MoE story lives in general PRs, plus
one brand-new issue that reframes the decode question.**

- Searches of ggml-org/llama.cpp for Qwen3-Coder-30B +
  RDNA4 / gfx1201 / 9070 returned **no performance
  issue** for this model. Nobody upstream is tracking
  this model's RDNA4 behavior as its own item.
- The RDNA4-relevant upstream work, all verified:
  - **PR #26199** "HIP: MMQ Dispatch config modification
    — separation of RDNA3, 3.5 from 4 and tune 4" —
    **MERGED** 2026-07-29. The RDNA4 MMQ table (Bob
    cites up to +13% at small batches on an R9700). The
    author's own note is the MoE-relevant line: "I have
    also found that **stream_k true helps a lot for
    Dense models and hurts MoE models**, we should find
    a way to make MoE vs Dense have different mmq
    dispatch configurations."
    https://github.com/ggml-org/llama.cpp/pull/26199
  - **PR #28102** — **MERGED** (Finding 6): gfx1201 FA
    tuning; author measured pp512 at depth going from
    ~164 to ~399 tok/s class on a 27B.
  - **PR #25587** "HIP: Tune RDNA4 MMQ tiles for Q6_K /
    Q2_K (gfx1201)" — **CLOSED, NOT MERGED.** This
    resolves Bob's stated uncertainty ("My reads
    disagreed on whether it was merged"): it was not.
    https://github.com/ggml-org/llama.cpp/pull/25587
  - **PR #31587** "vulkan: Re-enable large coopmat
    matmul configuration on fixed AMD proprietary
    drivers" — **MERGED** 2026-11-05 (Bob: correct,
    incl. the date). Needs Vulkan driverVersion ≥
    2.0.416; our driver is exactly 2.0.416 and Batch 1
    verified the 128×128 tile is on.
    https://github.com/ggml-org/llama.cpp/pull/31587
  - **PR #32395** "vulkan: reduce cm1 int8 MMQ
    performance gap between AMD shader compilers" —
    **OPEN** (filed 2026-11-16; Bob: correct). AMDVLK
    was ~15% behind RADV on the int8 prompt path; the PR
    claims +14–19% prefill on a 9070 XT. If it merges,
    it is a Windows-Vulkan prefill gain we have not yet
    picked up.
    https://github.com/ggml-org/llama.cpp/pull/32395
- **New since yesterday — the upstream home for Bob's
  #28:** **llama.cpp #33270** "Vulkan: MoE decode on
  RDNA4 is GPU-busy but uses only ~25% of memory
  bandwidth" — **OPEN**, filed **2026-11-28 22:39 UTC**,
  on a rig nearly identical to ours (Windows 11 Pro
  build 26300, RX 9070 XT, official Vulkan b12651).
  A 26B MoE fully resident in VRAM decodes at 50–67
  tok/s against a ~260–280 tok/s bandwidth roofline,
  GPU busy ~92%. Reporter's hypothesis: `MUL_MAT_ID`
  runs as "one small dispatch per (token, expert,
  matrix) — roughly 576 kernels of ~1.4 MB each per
  token," latency/occupancy-bound, not bandwidth-bound;
  he cites a third-party engine reaching ~220 tok/s on
  the same model family after cutting launches per step
  from 2222 to 585.
  https://github.com/ggml-org/llama.cpp/issues/33270
  - Read against our numbers: our Vulkan decode
    (194.44) moves ~1.5 GB/token ≈ 300 GB/s ≈ **47% of
    the 640 GB/s spec** — a better ratio than his ~25%,
    the same disease at half strength. This issue, not
    any ROCm thread, is where the "where does the other
    half of decode go" question now lives upstream. It
    is one day old; there is no fix.
- Also open and MoE-adjacent: **#33263** — Vulkan Gemma 4
  `ffn_down_exps` falling back to CPU since #28898
  (50–70% slower). A different model's bug; our Qwen3
  runs show no CPU fallback (decode at 194 with 15.4 GB
  dedicated residency). Not ours.
  https://github.com/ggml-org/llama.cpp/issues/33263

**Upstream fix we haven't picked up:** #26199 + #28102
are already in the on-box current builds (b12843 /
Lemonade b1391). #32395 (Vulkan int8 prefill) is a
genuine not-yet-available gain if it merges. #33270 has
no fix and no PR.

---

## Bottom line — what this sweep changes

1. **Two of our findings are, as far as upstream knows,
   ours alone:** the matched ROCm-vs-Vulkan decode gap
   as a filed report (Finding 3 — pattern corroborated,
   exact report absent), and the LM Studio hosted-prefill
   collapse (Finding 2 — no match at all). The second is
   the strongest unreported data point of the night.
2. **One citation in our own record is dead:** PrismML
   #49's "ROCm is immature on gfx1201" claim was
   retracted by its author (Finding 3). Don't cite it.
3. **Bob's list is accurate except Finding 6:** #26419
   never merged (closed unmerged yesterday); the FA fix
   is #28102, merged Sep 11, and we already hold it in
   both on-box builds.
4. **Nothing upstream fixes Finding 1** (LM Studio's
   missing hipblaslt tree, open 13 months) — and on our
   stack it costs nothing measurable anyway.
5. **The live upstream threads to watch:** #33270
   (MoE decode bandwidth — filed yesterday, our exact
   card/OS), #32395 (Vulkan int8 prefill, open PR),
   TheRock #9228 (MEC firmware fix "in the coming
   weeks," Linux-only), and lmstudio #1163 (any vendor
   package revision).
6. **Batch 2 is aimed at the right target:** Lemonade
   b1391 is verified real and current (ROCm 10.3,
   llama.cpp 3cadf64, built Nov 28). It is the only
   candidate vehicle for closing Finding 3's gap, and
   no upstream source claims it does — the measurement
   will be the first.
