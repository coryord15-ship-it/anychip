# RX 5700 XT Test Record

**Project:** Cory's RX 5700 XT (gfx1010, RDNA1) — the card AMD dropped from modern ROCm support.
**Charter (Cory, Dec 9, 2026):** make the abandoned card do things it was never meant to do. If the standard library can be made to work, build our OWN library for gfx1010 — write or generate the kernels, teach it (tune per shape), and catalog it (which kernel wins which shape, recorded). If the standard routes fail, find new ways the card can be used and create the library files for those instead. The internet gave up on this card; this project does not.

**Machine:** Ryzen 9 9900X3D PC with three GPUs — RX 9070 XT (gfx1201), RX 5700 XT (gfx1010), and the 9900X3D's integrated GPU (gfx1036). All tests below ran through Joe Link jobs on that PC. Every GPU script verifies its device by name/architecture before measuring, and every number in this record comes from the job outputs and queue state files kept in the project's records.

**Environment fingerprint (the Dec 8–9 stack):** Windows 11 Pro (26H2, build 26300). ROCm/TheRock nightly **10.1.0a20260822**; torch **2.15.0a0+rocm10.1.0a20260822**; HIP 7.16.26332. AMD display driver for the RX 5700 XT: **32.0.21045.29003** (RX 9070 XT: 32.0.32029.2010) — read off the PC on Dec 9, after the runs; it is the test driver on the assumption no driver update landed in between. System RAM: 2×16 GB DDR5-6400 kit run at the **DDR5-5600** baseline (FCLK 2000). Full fingerprint: `hidden_files/env-fingerprint-20261209.txt`. One honest gap: GPU clock/power states during the runs were never recorded, so the performance numbers below carry no per-run clock record.

**Record completeness (recovery pass, Dec 9, 2026):** every job's full output and the exact script version submitted for it were pulled from the PC's Joe Link job store into the project records (`hidden_files/<job-id>-output.txt`, `hidden_files/script-versions/<job-id>.py`). Each test below carries a "Record:" line. The only permanent gaps are the during-run GPU clock states (never captured) — everything else the Dec 9 gap audit flagged is now closed or noted per-test.

---

## Results at a glance

- **FP16 GEMM baseline (Dec 8):** works — 4.1–4.3 TF across the LLM shapes; this is the number everything else is measured against.
- **Tensile tuning sweep (Dec 8):** hypothesis REFUTED — all 14 candidate kernels per shape are bit-correct, and AMD's default pick (−320) is already the winner (within ±1% at every shape). The ~4.3 TF ceiling is in the kernels themselves, not the picking.
- **Tensile inventory (Dec 9):** done — mapped what kernel-library files the gfx1010 install actually ships.
- **iGPU first test (Dec 9):** FULL PASS after one failed attempt (a bug in our own test script, fixed and rerun).
- **Vulkan layer-split (Dec 9):** WORKS — a 30B model split across the 9070 XT + 5700 XT ran; ~4.7× slower than one card, so it's a capacity tool, not a speed tool.
- **Canary GEMM (Dec 9):** no silent corruption on either discrete card — cosine vs CPU reference 0.9999999+ at every shape; the harness's FAIL verdict was a tolerance-calibration artifact, explained in its section.
- **Draft-model fetch (Dec 9):** NO COMPATIBLE DRAFT FOUND — no small Qwen3.8 GGUF is published; the Qwen3 fallback failed the vocab test (151,936 vs 248,320).
- **Vocab + MTP probe (Dec 9):** BOTH hits — the on-disk Qwen3.5-4B shares the 27B's vocab (248,320), and all three 27B files keep their built-in MTP draft head.
- **Speculative bench (Dec 9):** DONE, baseline established — Qwen3.8-27B alone on the 9070 XT: **38.09 tok/s** mean generation. Speculative arms did not run, for documented reasons; no speedup claimed.
- **Vulkan quant A/B (Dec 9):** on the 5700 XT, Vulkan ran the 4B model at **86.80 tok/s** generation; the ROCm arm crashed — the ROCm llama.cpp build has no valid kernel image for gfx1010. No winner claimed (the A/B was incomplete by design).
- **INT8 GEMM probe (Dec 9):** INT8 WORKS on the 5700 XT — bit-exact correctness, **5.17–5.33 TOPS**, ~1.24–1.30× the FP16 baseline, via rocBLAS directly. The torch/hipBLASLt route fails: its Tensile library files for gfx1010 are missing.
- **MTP sidecar bench (Dec 9):** BLOCKED-WITH-REASON after two attempts. The official sidecar file downloads and verifies fine (our fix worked) — but the llama.cpp speculative binary access-violates while initializing the draft model, with a known-good file. The fit-off pivot (test 13) also crashed the same way — the MTP route now waits for a different llama.cpp build.

---

## The tests, in order

### 1. FP16 GEMM baseline — Dec 8, 2026

- **Jobs:** 20261208-232111 (first run — failed on our own bug: the nightly torch wheel doesn't declare numpy and the venv had none; fixed by pinning numpy 2.2.6), 20261208-232557 (run 2 — FULL PASS).
- **What/why:** the card's first real-hardware runs on the ROCm 10.1 nightly stack — does the 5700 XT compute correctly at all, and how fast is plain FP16 matrix math at the shapes LLM serving actually uses (M = 320–2048, N = K = 4096)?
- **Result:** run 2 FULL PASS — HIP pass (5700 XT enumerated as device 0), rocBLAS FP16 GEMM correctness pass, torch matmul pass on gfx1010; BF16 probe = not supported (rocblas status 2, expected on RDNA1). FP16 baseline **4.1–4.3 TF** flat across M = 320–2048, N = K = 4096 (14 candidate solutions per shape). These were the first real-hardware runs these gfx1010 nightlies had ever had.
- **Verdict:** the card works on the modern nightly stack. 4.1–4.3 TF is the baseline every later test compares against.
- **Record:** COMPLETE — full outputs and both submitted script versions recovered Dec 9 (gap audit G-3/G-5 closed). During-run GPU clocks never recorded (permanent, G-1).

### 1b. Tensile tuning sweep — Dec 8, 2026

- **Job:** 20261208-234732-gfx1010-tuning-sweep (exit 0; run dir run-20261208-234733).
- **What/why:** the follow-up question to the baseline — AMD's library ships 14 candidate kernels ("solutions") per shape and picks one by heuristic. If the pick is bad, free speed is sitting on the table. The sweep raced all 14 solutions per shape, bit-comparing each against the reference.
- **Numbers:** every solution at every shape was **bit-correct (max_abs_diff 0.0)**. Best solution per shape: −320 at M=320, 640, 768, 1024, and 2048; −313 at M=896 — and in every case the best time sat within ±1% of the time the default pick itself posted (the run-to-run noise band). In plain terms: **AMD's default pick (−320) is already the winner.** Two dog solutions (−326, −319) run at ~1.8 TF — a bad pick would cost 2.4×, and the default heuristic avoids them.
- **Verdict:** the selection-headroom hypothesis was REFUTED. The ~4.3 TF ceiling lives in the gfx1010 Tensile kernels themselves, not in the picking — any further GEMM speed has to come from new kernels (the charter's library work), not from re-picking shipped ones.
- **Record:** COMPLETE — full output and submitted script recovered Dec 9; this section was missing from the record entirely until the recovery pass (audit item: tuning sweep absent). During-run GPU clocks never recorded (permanent, G-1).

### 2. Tensile inventory — Dec 9, 2026

- **Job:** 20261209-003441
- **What/why:** a read-only map of what the gfx1010 install actually ships — which Tensile kernel-library files exist for the card, and whether any kernel-generation tooling is present. This decides whether "teach the library new kernels" can start from shipped files or has to start from source.
- **Numbers (from the job's full output, recovered Dec 9):** the gfx1010 test venv ships **110 Tensile files (10.1 MB)** for gfx1010, including `TensileLibrary_lazy_gfx1010.dat` and the INT8 (4xi8I) fallback kernels, plus the hipBLASLt DLL; the production venv ships **398 files (179.8 MB)** for gfx1201 including the hipBLASLt tree. **Tensile tooling scripts: 0 in either venv** — so generating new kernels means building Tensile from source or hand-writing kernels; there is no shipped generator to point at the card.
- **Verdict:** DONE (overnight queue item 1). The inventory's practical consequence shows up later in this record — the INT8 probe (test 11) found the hipBLASLt path unusable for gfx1010 despite the lazy library file being present, which is exactly the kind of gap this inventory was built to map.
- **Record:** COMPLETE — full output and submitted script recovered Dec 9 (the audit's clearest single-file gap, G-3, closed).

### 3. iGPU first test — Dec 9, 2026

- **What/why:** the same first-test treatment for the 9900X3D's integrated GPU (gfx1036) — is it exposed by the Windows ROCm nightly, and can it do HIP + rocBLAS + torch work?
- **First attempt — FAILED at the start gate:** the test script itself had a bug. Two memory-status structures in the script were missing a field (56 bytes where the Windows API requires 64), so the script's own opening system check errored out before any GPU work happened. Our bug, not the hardware's.
- **Fix and rerun:** the structures were corrected, the small piece was probe-tested first, and the rerun passed.
- **Verdict:** FULL PASS — the iGPU is a real, usable third device on this stack. (Jobs: 20261209-003708 failed attempt, 20261209-004533 ram-measure probe that isolated the struct bug, 20261209-004534-igpu-first-test-fix1 the passing rerun.)
- **Record:** COMPLETE — full outputs of all three jobs and their exact submitted scripts recovered Dec 9 (G-3/G-5 closed; the buggy attempt-1 script survives as its job folder's job.py, not just as a prose description).

### 4. Vulkan backend check + layer-split bench — Dec 9, 2026

- **Jobs:** 20261209-005611 (backend check), 20261209-005846 (layer-split bench; dual review PASS/PASS)
- **What/why:** can one model be split across two different-architecture cards on Windows? First the backend check established which llama.cpp builds even have a Vulkan backend: the lemonade b1391/b1392 builds are HIP-only (no ggml-vulkan.dll); the fork build at D:\YourProject\moe-arm2\fork has it, as do LM Studio's Vulkan backends.
- **How:** fork llama-bench, model Qwen3-Coder-30B-A3B Q4_K_M (17.35 GiB). Devices: Vulkan0 = 9070 XT, Vulkan1 = iGPU, Vulkan2 = 5700 XT.
- **Numbers:**
  - Control, 9070 XT alone: pp128 **486.96 t/s**, tg64 **59.30 t/s**. (llama-bench's fit/spill let it run despite the model exceeding VRAM — noted honestly in the log.)
  - Split across 9070 XT + 5700 XT (layer split, tensor split 2,1): pp128 **56.25 t/s**, tg64 **12.52 t/s**.
- **Verdict:** layer-split capacity pooling WORKS across mixed-architecture cards on Windows/Vulkan — with a heavy topology tax, ~4.7× slower generation than the single-card control. A capacity tool (run models too big for one card), not a speed tool.
- **Record:** COMPLETE — full outputs and submitted scripts for both jobs recovered Dec 9 (G-3 closed). During-run GPU clocks never recorded (permanent, G-1); no input hash taken (G-4 — the model's HF snapshot id is in the inventory record).

### 5. Canary GEMM — Dec 9, 2026

- **Job:** 20261209-005653 (dual review PASS/PASS)
- **What/why:** a tripwire test — run identical GEMMs on both discrete cards and compare against a CPU FP64 reference, to catch silent data corruption (the failure mode where a card returns wrong numbers without erroring).
- **Numbers:** cosine vs the CPU FP64 reference **0.9999999+ at every shape on both cards** — no silent-corruption signature. FP32 bmm PASS. FP32 GEMM max relative error 3.5e-4 against a 1e-4 tolerance (marginal). FP16 max elementwise relative error ~0.07–0.09 against a 0.02 tolerance — with near-identical values on BOTH architectures (0.083247 exactly), which shows the error comes from FP16 input quantization at K = 4096, not from GPU compute.
- **Verdict:** the harness as written returned FAIL on both cards, driven by tolerance calibration, not by wrong results. The follow-up (queued as the canary re-score) is to re-judge by cosine + RMS-relative error. The result was NOT forced into a pass.
- **Record:** COMPLETE — full output and the exact submitted script recovered Dec 9 (G-3 closed; the audit's G-5 uncertainty about this script's version is resolved — the job folder's copy is the version that ran).

### 6. llama.cpp inventory + speculative-decoding design note — Dec 9, 2026

- **Job:** 20261209-004812 (llamacpp-inventory, exit 0)
- **What/why:** before building the speculative-decoding bench, inventory what binaries and models the PC already has. The inventory found full llama.cpp tool suites in the lemonade b1391/b1392 build trees plus LM Studio's ROCm backends, and 23 unique GGUF models on disk.
- **Finding:** no suitable draft model existed on disk at that time. Of the files under 3 GB, 8 were vision projectors or an embedding model; the only small LLM was Qwen3.5-4B-UD-Q4_K_XL (2.99 GB), which the design note set aside as a different generation with no guaranteed vocab match.*
- **Verdict:** the bench was blocked on a draft model — which the next two tests resolved two different ways.
- **Record:** COMPLETE — full output and submitted script recovered Dec 9 (was already the nearest-to-complete test in the audit).

### 7. Speculative draft fetch — Dec 9, 2026

- **Job:** 20261209-073049-spec-draft-fetch (exit 0, ran 07:30:49–07:30:57)
- **What/why:** probe Hugging Face from the PC for a small same-family draft for the Qwen3.8-27B target (vocab 248,320, tokenizer gpt2), accepting a download only if the vocab count AND tokenizer match the target's.
- **Numbers:** Qwen3.8 small GGUF probes (0.6B / 1.7B / 4B, unsloth + Qwen) all returned HTTP 401 / not available. The fallback, unsloth/Qwen3-0.6B-GGUF, failed the vocab test: draft vocab **151,936** vs target **248,320**. Nothing was downloaded.
- **Verdict:** NO COMPATIBLE DRAFT FOUND. One useful sighting: the target's own repo does carry an MTP file (MTP/mtp-Qwen3.8-27B-Q4_0.gguf) — that becomes test 12.
- **Record:** COMPLETE — full output and the exact submitted script (with its three pre-submit safety fixes) recovered Dec 9 (G-3/G-5 closed).

### 8. Vocab sweep + MTP head probe — Dec 9, 2026

- **Job:** 20261209-075354-vocab-mtp-probe (exit 0, ran 07:53:54–07:53:56; dual review PASS/PASS)
- **What/why:** Cory's question — does a draft have to be Qwen, and can we make one from what we have? The probe read the headers of every GGUF on disk for a vocab match against the 27B, and scanned the 27B files' tensor lists for a retained MTP (multi-token prediction) draft head.
- **Numbers:** 13 GGUFs scanned; **7 share the target's vocab (248,320, tokenizer gpt2)**. The only small one is Qwen3.5-4B-UD-Q4_K_XL.gguf, **2.99 GB**. All three Qwen3.8-27B files carry `qwen35.nextn_predict_layers = 1` and **4 nextn tensors** (blk.64.nextn.eh_proj / enorm / hnorm / shared_head_norm) out of 866 tensors scanned.
- **Verdict:** DRAFT CANDIDATE FOUND + MTP HEAD PRESENT. Both of the speculative bench's un-block paths fired at once — a same-vocab draft was on the disk all along, and the 27B can in principle draft for itself.
- **Record:** COMPLETE — full output (every scanned file's path, size, and vocab) and submitted script recovered Dec 9 (G-3 closed).

### 9. Speculative bench — Dec 9, 2026 (four attempts)

- **What/why:** measure whether speculative decoding speeds up the 27B. Arms: A — target alone on the 9070 XT (the baseline); B — target on the 9070 + the 4B draft on the 5700; C — n-gram speculation, no draft model; D — MTP self-draft. Target: Qwen3.8-27B IQ4_XS (14.25 GB; the Q4_K_M at 16.46 GB exceeds the 9070's 16 GB before KV cache). Three fixed prompts × 128 tokens per arm. A speedup could only be claimed with all runs ok AND real acceptance statistics — that gate held through every attempt.
- **Attempt 1 — job 20261209-081310: NO BASELINE.** Arms A/C/D failed with rc=1, "main: --model-draft is required" — this build's llama-speculative demands a draft model even for the target-alone and draft-free arms, so the baseline could never run in that binary as scripted (a script design flaw). Arm B crashed with rc=3221226505, "ROCm error: invalid kernel file" on the 5700 XT — the lemonade-b1392 ROCm build carries no valid gfx1010 kernel for this path. Devices were verified by name correctly throughout (9070 = ROCm1, 5700 = ROCm0).
- **Attempt 2 — job 20261209-083647: NO BASELINE.** The baseline moved to llama-cli, but all 3 runs timed out at 420 s each: generation was visibly running at ~37.7–37.8 t/s (prompt eval 199.6–315.1 t/s), but llama-cli stayed in interactive mode awaiting input instead of exiting, so no run ever returned a usable number. Arm B not run (no Vulkan llama binary found; the ROCm route already evidenced broken). Arms C/D not run, fail-closed as designed.
- **Attempt 3 — job 20261209-091515: NO BASELINE.** The non-interactive fix (--single-turn) worked — all 3 baseline runs exited cleanly at 37.8 t/s (prompt eval 252.4 / 315.6 / 277.0 t/s) — but the script then discarded every run: its device-evidence rule required the run's own output to name the card, and llama-cli's output doesn't. A harness evidence problem, not a GPU problem.
- **Attempt 4 — job 20261209-093324: BASELINE ESTABLISHED — item DONE.** Arm A: 3/3 runs ok, generation **38.10 / 38.10 / 38.08, mean 38.09 t/s**; prompt eval 234.49 / 317.61 / 276.57 t/s; the device-evidence fix worked (banner names the expected card, 9070 / ROCm1). Arms B/C/D not run, with the evidence on record: no verified Vulkan llama binary exists for the 5700 draft route, the ROCm route is proven broken on that card (attempt 1), and the speculative binary offers no draft-free path for the n-gram/MTP arms.
- **Verdict:** DONE. The honest result is a solid baseline — **38.09 tok/s** for the 27B alone on the 9070 XT — and no speedup claimed. Each failed attempt failed on a different root cause (binary demands a draft → interactive-mode hang → evidence rule), and each fix is in the record above.
- **Record:** COMPLETE — full outputs of all four attempts and **all four per-attempt script versions** recovered Dec 9 from the job folders (G-3/G-5 closed — this was the audit's most version-sensitive test). During-run GPU clocks never recorded (permanent, G-1).

### 10. Vulkan quant A/B — Dec 9, 2026

- **Job:** 20261209-094701-vulkan-quant-ab (exit 0, ran 09:47:01–09:47:14)
- **What/why:** on the 5700 XT specifically — same model (Qwen3.5-4B-UD-Q4_K_XL), same bench, two backends: Vulkan vs ROCm llama.cpp. Which road actually serves AI on this card?
- **Numbers:**
  - Vulkan arm (fork llama-bench, 5700 XT = Vulkan2, verified by name): pp128 **615.50 t/s**, tg64 **86.80 t/s**, status ok.
  - ROCm arm (lemonade-b1392 llama-bench, card isolated via HIP_VISIBLE_DEVICES, banner confirmed "AMD Radeon RX 5700 XT, gfx1010"): crashed, rc=3221226505, **"ROCm error: device kernel image is invalid"** at kernel launch.
- **Verdict:** A/B INCOMPLETE by design — no winner claimed, because the verdict gate requires both arms ok. The substantive finding stands on its own: on the 5700 XT today, **Vulkan serves this model at 86.8 tok/s generation; the ROCm llama.cpp build cannot launch a kernel on the card at all.** Same root evidence as the speculative bench's arm B crash.
- **Record:** COMPLETE — full output (saved locally from the start) and the exact submitted script recovered Dec 9 (G-5 minor closed). During-run GPU clocks never recorded (permanent, G-1).

### 11. INT8 GEMM probe — Dec 9, 2026

- **Job:** 20261209-100249-int8-gemm-probe (exit 0, ran 10:02:50–10:03:20)
- **What/why:** INT8 matrix math is the biggest single lever for old-card inference (smaller weights, integer throughput) — but only if the card can do it at all. Two routes tested: torch's built-in `_int_mm`, and rocBLAS `gemm_ex` called directly. Integer inputs, an exact int64 CPU reference, and exact-zero error required before any timing counted. Device verified first: HIP device 0 "AMD Radeon RX 5700 XT", arch gfx1010 confirmed in the child process before any rocBLAS use.
- **Numbers:**
  - Correctness (rocBLAS route): **EXACT, max_abs_diff 0**, at both 256×256×256 and 320×4096×4096.
  - Speed (N = K = 4096): M=320 **5.17 TOPS**, M=576 **5.24**, M=1024 **5.31**, M=2048 **5.33**; cube 4096³ **5.33 TOPS**. That's **~1.24–1.30× the FP16 baseline** (4.1–4.3 TF), flat across shapes like FP16 — kernel-bound, not pick-bound.
  - torch route: `_int_mm` is present but errors (HIPBLAS_STATUS_INVALID_VALUE in the hipBLASLt heuristic) because rocblaslt cannot load **TensileLibrary_lazy_gfx1010.dat** / **Kernels.so-000-gfx1010.hsaco** — those files are absent for gfx1010.
- **Verdict:** INT8 GEMM WORKS on the 5700 XT — via rocBLAS directly, NOT via hipBLASLt / torch._int_mm. The integer path exists at the rocBLAS level even though the Lt/Tensile layer above it is missing. This result is also a direct input to the FSR feasibility item: RDNA1 INT8 through rocBLAS is real but modest at ~5.3 TOPS.
- **Record:** COMPLETE — full output (saved locally from the start), the exact submitted script, and the probe's structured results JSON (`hidden_files/int8-probe-results.json`, pulled from the PC Dec 9 — it also carries SHA-256 hashes of the loaded amdhip64/rocblas DLLs) are all in the project records. During-run GPU clocks never recorded (permanent, G-1).

### 12. MTP sidecar bench — Dec 9, 2026 (first attempt)

- **Job:** 20261209-100842-mtp-sidecar-bench (exit 0, ran 10:08:42–10:09:24)
- **What/why:** Cory's ask — "can we make a draft file or whatever is needed?" Stage 1 obtains the MTP draft sidecar for the 27B (download the official file from the target's own repo, or carve the head out of the on-disk 27B); stage 2 benches the 27B drafting for itself against the 38.09 t/s baseline from test 9.
- **What happened:** the download SUCCEEDED (official file, expected size 1,369,590,656 bytes) — but the script's own verifier then REJECTED it for containing non-nextn tensors and deleted it. The verifier's assumption was wrong: the official sidecar is a full draft model — token_embd.weight, output.weight, output_norm.weight, and the full blk.64.* layer (attention/FFN/norms) PLUS the 4 nextn tensors. The fallback carve then did exactly what the (wrong) spec said — a nextn-only file with 4 tensors — and llama-speculative cannot load that as a draft model: "check_tensor_dims: tensor token_embd.weight not found", then an access violation (rc=3221225477) on all 3 runs. The LM Studio gate was positively clear (connection refused = LM Studio not running); devices verified by name.
- **Verdict:** NO VERDICT — bench incomplete, 0/3 runs ok, no speedup claimed. First failure for this item, not blocked. The fix is specified in the queue state: the verifier must accept the official file's real tensor set, and the carve fallback must mirror that same set (embed, output, output_norm, blk.64.*, nextn.*) so a carved file is loadable too — then re-review and resubmit.
- **Attempt 2 — job 20261209-101432 (exit 0, ran 10:14:32–10:15:12):** the fix WORKED for stage 1 — the official sidecar downloaded (1,369,590,656 bytes) and verified: 18 tensors (full-draft set incl. all 4 nextn), vocab 248,320, arch qwen35. Stage 2 then crashed on all 3 runs with an access violation (rc=3221225477) inside llama.dll, in the memory-fit / model-init path (common_fit_params → llama_init_from_model) — the speculative binary crashes while initializing the draft model even with the official, verified file. LM Studio gate positively clear; devices verified by name (9070 XT = ROCm1).
- **Verdict (item):** BLOCKED-WITH-REASON. Two stage-2 attempts, same crash signature in the binary's draft path; the second attempt rules out our file as the cause. The MTP idea itself is not disproven — the binary is. A pivot is queued (item 3c): retry with the binary's fit pass disabled and explicit memory parameters; if it still crashes, the MTP route waits for a different llama.cpp build.
- **Record:** COMPLETE for both attempts — full outputs (attempt 1 saved locally from the start; attempt 2 recovered Dec 9) and **both per-attempt script versions** recovered from the job folders (G-5 closed). The official sidecar's SHA-256 was never taken before the attempt-1 script deleted its copy (G-4) — content remains pinned by repo + filename + exact size (1,369,590,656 bytes), and the hash should be taken on any future download.

### 14. FSR on RDNA1 — Stage 1 feasibility — Dec 9, 2026

- **What/why:** Cory's headline target — a good FSR running on the 5700 XT. Stage 1 is research only: can an FSR 4-class upscaler ever run on RDNA1, and if so, whose work gets it there? Full document with cited sources: `hidden_files/fsr-rdna1-feasibility.md`.
- **Findings:** FSR 1/2/3.1 are open shader code and officially support the RX 5000 series — the floor and the integration contract already exist on this card. Official FSR 4 as shipped cannot run: its FP8 WMMA path is RDNA4-only, and AMD's later INT8 backport of the model stopped at RDNA2 (the current SDK falls back to FSR 3.1.6 on RDNA1). The card's one real ISA gap is no native integer dot product — but INT8 dot products are provably executable on this exact 5700 XT two ways: our own INT8 probe (test 11, rocBLAS exact at 5.17–5.33 TOPS) and the community's SDWA byte-select emulation of DP4A on gfx1010 in shipping inference code.
- **Verdict:** **BUILDABLE BY US.** What's missing is porting work — FP16-packed and SDWA-INT8 fallback kernels for the model's inference step — which is the hand-written-kernel work this project already chartered. Honest qualifications, in the document: no FSR 4 run on gfx1010 has ever been verified anywhere, performance above 1080p is an estimate, and the leaked source's distribution status is unsettled. Item 4b expands into the Stage 2 build, gated: first an OptiScaler force-enable test, then an offline harness with hand-written kernels, quality and fps reported honestly against FSR 3.1 on the same card.

### 13. MTP fit-crash pivot — Dec 9, 2026

- **Job:** 20261209-103128-mtp-fit-pivot (exit 0, ran 10:31:28–10:31:54; dual review PASS/PASS by the main agent)
- **What/why:** test 12's crash trace ran through the binary's memory-fit pass (common_fit_params). Hypothesis: disable fit (`--fit off`, verified in the binary's own `--help`) and pass explicit memory parameters (`-ngl 99`, `-c 4096`, `--device-draft` pinned to the 9070 XT by name) so no fit pass runs — does the draft-mtp bench then work? The on-disk official sidecar was re-verified first (1,369,590,656 bytes, 18 tensors incl. all 4 nextn, vocab 248,320, arch qwen35); never re-downloaded or modified.
- **What happened:** all 3 runs crashed with the same access violation (rc=3221225477, 0xC0000005) inside llama.dll, via llama_init_from_model; the fit path was named in 0 of the run outputs. LM Studio gate positively clear; devices verified by name (9070 XT = ROCm1).
- **Verdict:** HYPOTHESIS REJECTED — item BLOCKED-WITH-REASON. The crash is not the fit pass; this build's (lemonade-b1392) draft-mtp path is dead. The MTP route waits for a different llama.cpp build — a future pivot tied to the kernel-library toolchain work (item 9). No speedup claimed; the 38.09 t/s baseline stands untouched.
- **Record:** full output saved in the project records (`hidden_files/mtp-fit-pivot-103128-output.txt`). GPU clock/power state was unavailable at start and end (no amdsmi/rocm-smi in the project venvs) — the script reported that in-band both times; logged as a gap, not hidden.

### 15. FSR Stage 2, Gate 1 — force-enable inventory — Dec 9, 2026

- **Job:** 20261209-104623-fsr-gate1-force-enable (exit 0, ran 10:46:23–10:46:37; dual review PASS/PASS after a 5-defect correctness fix round)
- **What/why:** Gate 1 of the FSR Stage 2 build (test 14) is an OptiScaler force-enable experiment — but only if the prerequisites exist on the PC. This v1 job was a strictly read-only inventory: is there a hostable DX12/FSR game, an OptiScaler install, and an FSR upscaler DLL (`amd_fidelityfx_upscaler_dx12.dll`)? No downloads, no installs, no game-file writes, no launches.
- **Findings:**
  - **No OptiScaler installation** in any bounded location searched (no `OptiScaler.ini`, no OptiScaler DLLs).
  - **No FSR upscaler DLL** on disk in the bounded locations.
  - **One suitable host candidate: 3DMark** (Steam), classified on real FSR evidence in its folder (`bin/x64/LICENSES/fidelityfx_spd.txt`). Other titles (AION 2, Throne and Liberty, LOCKDOWN Protocol, Rocket League, Secrets of Solari Playtest) showed no FSR evidence in the bounded scan; Unreal Engine 5.8 rated "possible" on DX12 evidence only.
  - Devices verified by name and arch: 5700 XT = gfx1010 (three torch venvs + ROCm0), 9070 XT = gfx1201. LM Studio gate clear.
- **Verdict:** NOT-RUN, INDETERMINATE/TRUNCATED — the force-enable test could not run (prerequisites absent), and three game trees (AION 2, Rocket League, UE 5.8) hit the scan's 600-file cap, so "missing" cannot be asserted for those trees. The inventory itself — Gate 1 v1's deliverable — is complete and honest. Follow-up queued as Gate 1b: stage the official OptiScaler release into a staging folder only (no game mutation), verify and inventory what it bundles, and deep-rescan only the three truncated trees.
- **Record:** the saved output is the Joe Link agent's 20,000-character output tail (`hidden_files/fsr-gate1-force-enable-104623-output.txt`) — it contains the full verdict and structured RESULT_JSON, but the output's env-header head is not recoverable through the agent API; logged as a gap, not hidden. GPU clock/power unavailable at start and end (no amdsmi/rocm-smi in the project venvs), reported in-band by the script. Exact submitted script snapshotted in the project records.

### 16. FSR Stage 2, Gate 1b — OptiScaler prerequisite staging — Dec 9, 2026

- **Job:** 20261209-110124-fsr-gate1b-prereq-stage (exit 0, ran 11:01:24–11:01:34; dual review PASS/PASS after two fix rounds)
- **What/why:** Gate 1's follow-up: download the official OptiScaler release into a staging folder only (no game-folder mutation, no install), verify the archive (size/hash from release metadata), inventory what it bundles, and deep-rescan only the three trees Gate 1's scan had truncated.
- **Findings:**
  - **Staging failed at asset resolution:** the script resolved the release (tag v0.9.5, github.com/optiscaler/OptiScaler) but its release-zip asset pattern matched **0 candidates**, so nothing was downloaded or extracted. The release exists — this is a pattern bug in our script, failure #1 for Gate 1b, not a verdict on OptiScaler.
  - **Deep rescan found the target DLL:** the AION 2 tree scanned complete (1,160 files) and contains `amd_fidelityfx_upscaler_dx12.dll` (22,348,552 bytes) under its FSR plugin folder — a real host candidate with the upscaler DLL in-tree, which Gate 1's capped scan had missed. Rocket League and UE 5.8 trees still hit the 20,000-file cap, so they stay indeterminate.
  - Devices verified by name and arch (5700 XT gfx1010, 9070 XT gfx1201); LM Studio gate clear.
- **Verdict:** NOT-RUN — prerequisite staging failed (asset pattern matched nothing); assemblable from staging: false. A builder fix is already dispatched: determine the release's real asset names, match fail-closed with all names logged, and handle the real archive format honestly.
- **Record:** full verdict + RESULT_JSON saved in the project records (`hidden_files/fsr-gate1b-prereq-stage-110124-output.txt`, the agent's 20,000-char output tail; env-header head not recoverable via the agent API — same logged gap as test 15). GPU clock/power unavailable at start and end (no amdsmi/rocm-smi in the project venvs), reported in-band. Exact submitted script snapshotted in the project records.

### 17. FSR Stage 2, Gate 1b retry — OptiScaler staged — Dec 9, 2026

- **Job:** 20261209-110840-fsr-gate1b-prereq-stage (exit 0, ran 11:08:40–11:08:52; dual review PASS/PASS after the asset-pattern fix)
- **What changed:** the release's real asset is a .7z, not a .zip — `Optiscaler_0.9.5-final.20261116.7z`. The fixed script matches .zip/.7z fail-closed, logs every asset name, and enforces the GitHub API's SHA-256 digest on download and reuse.
- **Findings:**
  - **Archive verified and extracted in staging only:** exact size 70,418,897 bytes, SHA-256 matching the release metadata; extracted with the PC's own 7-Zip (archive listing zip-slip-validated first) — 23 files, inventory complete, including `OptiScaler.dll`, `OptiScaler.ini` (already carries `Fsr4ForceEnableInt8=auto`), and `amd_fidelityfx_upscaler_dx12.dll` (57,664,272 bytes).
  - **Assemblable from staging: true.** No install was performed; nothing was written outside the staging folder; nothing was launched.
  - Deep rescan unchanged: AION 2's in-tree upscaler DLL confirmed; Rocket League and UE 5.8 trees still truncate at the 20,000-file cap and stay indeterminate.
  - Devices verified by name and arch (5700 XT gfx1010); LM Studio gate clear. The standing caveat applies: a DLL's filename alone cannot prove the INT8 build vs the FP8 build.
- **Verdict:** **STAGED** — Gate 1b's deliverable is complete. Next is Gate 1c: a reversible force-enable install into 3DMark (a benchmark — chosen over AION 2, a live online game, to keep anti-cheat/account risk at zero), with backups before any overwrite and a hash-verified restore mode.
- **Record:** full verdict + RESULT_JSON saved in the project records (`hidden_files/fsr-gate1b-prereq-stage-110840-output.txt`, the agent's 20,000-char output tail; env-header head not recoverable via the agent API — same logged gap as tests 15–16). GPU clock/power unavailable at start and end, reported in-band. Exact submitted script snapshotted in the project records.

### 18. INT8 weight path — library file #1, first run — Dec 9, 2026

- **Job:** 20261209-111238-int8-weight-path (formally FAILED, exit 13, ran 11:12:38–11:13:13; dual review PASS/PASS after the ship-target fix) — read the verdict below before the status scares you.
- **What/why:** item 4c turns test 11's proven rocBLAS INT8 route into a usable, importable module (`gfx1010_int8.py`): per-channel weight quantization + per-token activation quantization, gemm_ex INT8 in / INT32 out, dequantized to FP16. It ships into the gfx1010 venv only if every test passes.
- **Findings — every test passed:**
  - **Exactness gate:** the module's raw INT8 GEMM is bit-exact vs an int64 reference (max abs diff 0) at 256×256×256 and 320×4096×4096.
  - **Quantized linear vs CPU reference:** relative RMS error 0.01117 against the up-front 5% tolerance (max abs err 0.0479, cosine 0.99994) at M=64, K=1024, N=512.
  - **Timing (N=K=4096):** INT8 gemm 5.18 / 5.20 / 5.27 / 5.31 TOPS at M=320 / 576 / 1024 / 2048, vs FP16 3.99 / 4.01 / 4.07 / 4.10 TF — the INT8 path beats the FP16 path at every LLM shape. Honest cost: end-to-end module forward (host quantization included) is slower — 8.48 ms at M=320 and 92.2 ms at M=2048 vs the raw gemm's 2.07 / 12.95 ms.
  - **GGUF shape replay:** six real Qwen3.5-4B linear shapes replayed through the module, relative RMS 0.0118–0.0129 — all pass.
  - **The module shipped:** copied into the venv and verified by SHA-256 (`venv-gfx1010\gfx1010_int8.py`).
- **Verdict:** the job's formal status is FAILED on a cosmetic crash *after* everything succeeded: the child died formatting its final PASS verdict string (a %-format type error), so the parent reported "failed" and emitted no catalog entry. The measurements and the shipment above are from the job's own completed stages and stand. A fix for the verdict string is in build; the rerun will emit the catalog entry properly (its ship stage will find the identical module already in place). Library catalog entry #1 is therefore recorded from the rerun, not from this run.
- **Record:** full output saved in the project records (`hidden_files/int8-weight-path-111238-output.txt`). GPU clock/power unavailable at start and end (no amdsmi/rocm-smi in the project venvs), reported in-band. Exact submitted script snapshotted in the project records.
- **Rerun (same day):** job 20261209-112351-int8-weight-path, exit 0 — clean PASS with the verdict string fixed (a literal `%` had parsed as a format conversion). All tests passed again (INT8 range 5.18–5.30 TOPS this run), the ship stage found the identical module already in place, and the job emitted catalog entry #1, now recorded in the project's library catalog (`hidden_files/library-catalog.md`). **Item 4c DONE: library file #1 exists, is shipped in the venv, and is cataloged.**

### 19. FSR Stage 2, Gate 1c — force-enable install into 3DMark — Dec 9, 2026

- **Job:** 20261209-112930-fsr-gate1c-force-enable-install (exit 0, ran 11:29:31–11:29:41; dual review PASS/PASS after the host-identity, restore-safety, and ini round-trip fixes)
- **What/why:** install the staged OptiScaler (test 17) reversibly into 3DMark — a benchmark, chosen over AION 2 (a live online game) to keep anti-cheat/account risk at zero — with `Fsr4ForceEnableInt8=true` on the installed ini, backups before any overwrite, and a hash-verified `--restore` mode in the same script.
- **Findings:**
  - **Install completed:** the full extract set was copied into 3DMark's `bin\x64` (including the `dxgi.dll` proxy and `amd_fidelityfx_upscaler_dx12.dll`, 57,664,272 bytes); the backup manifest exists in all three copies (job folder, beside the install, backup folder) and byte-copy backups were taken first — including the one pre-existing file overwritten, `libxess.dll`.
  - **Force-enable set:** the installed `OptiScaler.ini` key was rewritten `Fsr4ForceEnableInt8=auto` → `=true`, byte-preserving otherwise, and the post-edit hash was recorded in the manifest so `--restore` can remove it (the round-trip was reviewer-verified: a tampered ini is still refused).
  - **Launch not-run:** no verifiable non-interactive route exists on disk (no command-line executable + benchmark definition pair), so nothing was launched and no engagement is claimed. The standing caveat applies in full: a DLL filename cannot prove the INT8 build vs the FP8 build, and which GPU 3DMark would render on is not controllable by the script.
  - Devices verified by name and arch (5700 XT gfx1010); LM Studio gate clear.
- **Verdict:** **INSTALLED, LAUNCH NOT-RUN** — Gate 1c's deliverable (the reversible install + force-enable setting) is complete at its stated honest ceiling. The force-enable refusal map now stands: the pieces a from-scratch upscaler (the <game-engine> Scaler) must supply are the launch/render proof and the INT8 inference path itself.
- **Record:** saved output is the agent's 20,000-char tail (`hidden_files/fsr-gate1c-force-enable-install-112930-output.txt` + status JSON; the RESULT_JSON head/verdict string sits outside the tail — the install, ini, and launch facts above are all inside it). GPU clock/power unavailable at start and end, reported in-band. Exact submitted script snapshotted in the project records.

### 20. Records retest — the headline numbers, fully documented — Dec 9, 2026

- **Job:** 20261209-113658-records-retest (exit 0, ran 11:36:58–11:38:13; dual review PASS/PASS)
- **What/why:** Cory's order (Dec 9, 10:19): "retest what you have to for the numbers." The recovery pass closed every recoverable record gap; the one permanent gap (G-1) was that GPU clock/power state was never recorded for the Dec 8–9 perf runs. This job reran the four headline measurements under the full documentation standard (environment header, device verified by name + arch, full output saved, exact submitted script snapshotted). The tuning sweep was recovered from the PC job store, so it was NOT rerun.
- **Results — every number reproduces:**
  - **FP16 GEMM (5700 XT):** 4.16–4.32 TF across M=320–2048, N=K=4096 (original: 4.1–4.3 TF). Correctness gate passed (max abs diff 0.0).
  - **INT8 GEMM (5700 XT):** 5.17–5.30 TOPS (original: 5.17–5.33 TOPS). Exact-int64 gate passed (max abs diff 0) at both gate shapes.
  - **27B baseline (9070 XT):** generation mean 38.07 tok/s over the same 3 prompts (original: 38.09 tok/s); 3/3 runs ok.
  - **Vulkan 4B (5700 XT):** pp128 614.47 t/s, tg64 86.73 t/s (original: 615.50 / 86.80 t/s).
- **Verdict:** **ALL 4 STAGES OK** — the Dec 8–9 headline numbers stand, now backed by a fully documented rerun. One honest remainder: GPU clock/power is *still* unavailable — no amdsmi/rocm-smi exists in the project venvs, so there is no route to sample it; the job attempted it at start and end and reported it in-band. G-1 is now a missing-tool problem, not a missing-record problem, and every future perf job keeps attempting it.
- **Record:** full output saved in the project records (`hidden_files/records-retest-113658-output.txt` + status JSON; RESULT_JSON complete inside the tail). Exact submitted script snapshotted in the project records.

### 21. INT4 GEMM probe — parity set — Dec 9, 2026

- **Job:** 20261209-114459-int4-gemm-probe (exit 0, ran 11:44:59–11:45:31; dual review PASS/PASS after the child-launch safety fix)
- **What/why:** the capability-parity question for INT4 — RDNA4 does INT4 natively (a headline TOPS number); can gfx1010 do INT4 GEMM at all, by any honest route?
- **Findings:**
  - **Native route: not available.** No 4-bit integer datatype was found in the installed stack's headers, and no other direct route verified (hipBLAS scan: no INT4 enum entry; torch exposes no INT4 matmul — `_int_mm` is INT8-only). Honest caveat: the header probe's parsed enum maps came back empty — the only header located was torch's ATen `hipblas.h`, no `rocblas-types.h` was found in the searched paths — so the native absence is "not found in the searched locations," not a parsed-enum proof. A future header hunt could firm this up.
  - **Emulated route: WORKS, exact.** Values stored packed 2-per-byte in INT4 range [−8,7], unpacked to INT8 at the boundary (host-side), then the proven rocBLAS gemm_ex INT8 path: bit-exact vs an int64 reference over the INT4 values (max abs diff 0) at 256³ and 320×4096×4096. GEMM speed 5.18 / 5.22 / 5.30 / 5.33 TOPS at M=320 / 576 / 1024 / 2048 — the INT8 rate, as expected.
  - **The honest cost:** host unpack takes 48.0–79.5 ms per shape (median of 5), dwarfing the GEMM itself (2.1–12.9 ms) — the TOPS figure is the GEMM rate, not end-to-end. A fused in-kernel unpack is the obvious follow-up lever and belongs to the hand-written-kernel items (8/9).
- **Verdict:** **INT4 CAN DO on gfx1010 — EMULATED, exact, 5.18–5.33 TOPS at the GEMM**, with the unpack overhead measured and stated. Parity claim earned for INT4 in the functional sense the project defined (native/shimmed/emulated, speed and cost recorded honestly).
- **Record:** full output saved in the project records (`hidden_files/int4-gemm-probe-114459-output.txt` + status JSON; RESULT_JSON complete inside the tail). GPU clock/power unavailable at start and end, reported in-band. Exact submitted script snapshotted in the project records.

### 22. FP8 emulation probe — parity set — Dec 9, 2026

- **Job:** 20261209-115356-fp8-emulation-probe (exit 0, ran 11:53:56–11:54:28; dual review PASS/PASS after the EMULATED-labeling fix)
- **What/why:** RDNA4 runs FP8 matrix natively; RDNA1 has no FP8 hardware. Test the emulation route: values stored as FP8 (E4M3) bytes, decoded to FP16 at the boundary, GEMM via the proven FP16 rocBLAS path — with the error measured honestly against both the original inputs and an FP16 control.
- **Findings:**
  - **Codec proven first:** the OCP E4M3FN codec (bias 7, max normal 448, NaN-only special) passed its in-script unit test before any GPU work — all-256-value round-trip, ties-to-even, saturation, and a vectorized-vs-scalar cross-check.
  - **The GEMM loses nothing:** GEMM-only relative RMS error 0.000208 — identical to the plain FP16 control (0.000208) at both correctness shapes; the up-front gate passed at every shape. Decoding FP8→FP16 and running FP16 GEMM is arithmetically exactly as good as FP16 GEMM.
  - **The format itself is the cost:** total error vs the original FP32 inputs is 3.75% relative RMS at every shape — that is E4M3's 3-mantissa-bit quantization (each input matrix carries ~2.65% quantization error before any math happens). For comparison, FP16's total error is 0.036% — the FP8 premium is ~104×, and it is a property of the FP8 format on any hardware, not of this emulation.
  - **Speed:** 4.07 / 4.10 / 4.18 / 4.20 TF at M=320 / 576 / 1024 / 2048 — the FP16 rate, at half the storage (1 byte per value vs 2). Host encode costs ~790–895 ms per shape (decode ~21–23 ms), reported separately and never folded into the GEMM number; a fused in-kernel decode is the follow-up lever (items 8/9).
- **Verdict:** **FP8-format GEMM CAN DO on gfx1010 — EMULATED, working, with its error measured**: GEMM arithmetic at FP16 fidelity, format quantization error 3.75% rel RMS, FP16 speed, half the storage. Parity claim earned for FP8 in the project's functional sense.
- **Record:** full output saved in the project records (`hidden_files/fp8-emulation-probe-115356-output.txt` + status JSON; RESULT_JSON complete). GPU clock/power unavailable at start and end, reported in-band. Exact submitted script snapshotted in the project records.

### 23. Second-seat serving smoke — the 5700 XT serves alone — Dec 9, 2026

- **Job:** 20261209-115941-second-seat-serving (exit 0, ran 11:59:41–11:59:52; dual review PASS/PASS — the safety review set the daemon-stop precedent recorded in the project state file)
- **What/why:** prove the 5700 XT as an independent second servant: serve Qwen3.5-4B from the 5700 XT alone (fork llama-server, Vulkan), answer one fixed prompt over its localhost API, and stop the server cleanly.
- **Findings:**
  - **Served standalone at 80.07 tok/s** generation (server-reported timings, 128 tokens predicted; prompt eval 24.72 t/s). The 5700 XT was matched by name as Vulkan2 and pinned via `--device`; the server log named no card, so the run is trusted via the by-name setup pinning under the project's three-rule evidence standard. (For scale: the same model on the same card via llama-bench in test 10 measured tg64 86.80 t/s — a serving number modestly below the raw bench number, as expected with server overhead.)
  - **Clean stop proven:** the server (the script's own child) stopped on the graceful signal, and port 18173 was verified closed afterward; the stop report is in the job's RESULT_JSON.
  - LM Studio gate clear; devices and model verified by name, size, and path.
- **Verdict:** **SECOND SEAT PROVEN** — the 5700 XT independently serves a real model at 80 tok/s over an HTTP API, started and stopped cleanly by the job. The card is a working second servant, not just a bench subject.
- **Record:** full output saved in the project records (`hidden_files/second-seat-serving-115941-output.txt` + status JSON; RESULT_JSON complete). GPU clock/power unavailable at start and end, reported in-band. Exact submitted script snapshotted in the project records.

### 24. Canary re-score — the calibrated ruler — Dec 9, 2026

- **Job:** 20261209-120627-canary-rescore (exit 0, ran 12:06:27–12:06:33; dual review PASS/PASS)
- **What/why:** the Dec 9 canary (test 5) was recorded FAIL-as-written under a max-elementwise-relative tolerance, with the record itself noting the ruler looked miscalibrated for FP16 GEMM. This job re-judged it properly: the retained original output holds only max-rel + cosine (no RMS, no raw tensors), so a record-only re-judge was impossible — the canary shapes were rerun on the 5700 XT (same seed, shapes, and FP64 reference as the original) with BOTH rulers applied to the same fresh outputs.
- **Findings (per shape):**
  - FP16 GEMMs (M=320/1024/2048): max elementwise rel 0.071 / 0.083 / 0.088 — **fail** the original 0.02 bar — while cosine is 0.99999994 and rel RMS is 0.00036 — **pass** the calibrated rulers with ~140× margin.
  - FP32 GEMM: max rel 0.00035 fails even the FP32 0.0001 bar, with rel RMS 1.1e-6. The FP32 batched shape passes both rulers; the FP16 batched shape splits the same way as the GEMMs (max rel 0.0217, rel RMS 0.00036).
- **Verdict:** **FAIL under the original ruler, PASS under the calibrated rulers** — the expected split, now proven numerically: max elementwise relative error is dominated by single near-zero reference elements, while the card's actual GEMM output is accurate to ~3.6e-4 RMS. The Dec 9 canary FAIL was a ruler defect; the hardware output was sound. This closes test 5's open question.
- **Record:** full output saved in the project records (`hidden_files/canary-rescore-120627-output.txt` + status JSON; RESULT_JSON complete). GPU clock/power unavailable at start and end, reported in-band. Exact submitted script snapshotted in the project records.

### 25. BF16 shim — library file #2 — Dec 9, 2026

- **Job:** 20261209-121730-bf16-shim (exit 0, ran 12:17:31–12:17:42; dual review PASS/PASS after the route-coverage fix)
- **What/why:** item 7's deliverable — a torch-level shim (`gfx1010_bf16.py`) that intercepts BF16 `torch.matmul` / `F.linear` calls on the 5700 XT, upconverts in-range tensors to FP16 (lossless), computes, and returns BF16; any out-of-FP16-range element routes the whole call to FP32, never clipped.
- **Findings:**
  - **All tests pass, module shipped** into the gfx1010 venv (SHA-verified). Shimmed correctness: worst matmul rel RMS 0.00170 against the up-front 1% bar, with every shape's FP16 route *asserted* taken (the first review round caught the FP16 route being silently untested — the fix band-limited the test inputs and added per-shape route assertions; this run's numbers are the real route's).
  - **Range test:** values at 1e5 and in FP16-subnormal territory took the FP32 route with exactly the expected 512 elements, rel RMS 0.00226. **No-regression:** FP16/FP32 work is bitwise identical with the shim on vs off.
  - **Speed (torch F.linear, N=K=4096):** shimmed BF16 1.29 / 1.61 / 1.94 TF vs FP16 2.23 / 2.44 / 2.51 TF at M=320 / 576 / 1024 — a 1.72× / 1.51× / 1.29× conversion overhead that shrinks as M grows. (Torch-level figures; the raw rocBLAS FP16 numbers in test 20 are a different path.)
  - **Baseline surprise, recorded honestly:** unshimmed BF16 matmul and linear *succeeded* on this stack in this job (rel RMS 0.00167). The Dec 8 "rocblas status 2" was a direct rocBLAS BF16 gemm_ex probe; torch's own BF16 path evidently routes differently. The shim's value is a guaranteed, range-safe BF16 route — not a rescue from a hard torch-path failure.
- **Verdict:** **PASS — BF16 CAN DO on gfx1010 via the shim**, cataloged as library entry #2 (`hidden_files/library-catalog.md`). Parity claim for BF16 stands on the shim's own measured tests.
- **Record:** full output saved in the project records (`hidden_files/bf16-shim-121730-output.txt` + status JSON; RESULT_JSON complete). GPU clock/power unavailable at start and end, reported in-band. Exact submitted script snapshotted in the project records.

### 26. Fused attention kernel — attempt 1 failed at the device gate — Dec 9, 2026

- **Job:** 20261209-122745-fused-attention (FAILED, exit 21, ran 12:27:45–12:27:48; dual review PASS/PASS before submission)
- **What/why:** item 8's first run of the hand-written HIP fused-attention kernel (hipcc, gfx1010). It never reached compilation.
- **Findings:**
  - The child's device gate required the card's `gcnArchName` to equal `"gfx1010"` exactly, but torch reports this card as `"gfx1010:xnack-"` — so the gate rejected the correct card and the job stopped in 3 seconds. The job's own FATAL line lists the card it rejected: index 0, AMD Radeon RX 5700 XT, arch `gfx1010:xnack-` (the 9070 XT reports gfx1201, the iGPU gfx1036).
  - This is a script bug, not a hardware or toolchain result: hipcc was present in all three venvs, the LM Studio gate was clear, and no kernel was compiled or launched.
- **Verdict:** **NOT-RUN — attempt 1 failed on an exact-equality arch check.** A fix is in the queue (accept `gfx1010` or the `gfx1010:` feature-suffix form at both gate sites; everything else still fails closed), after which the item re-reviews and resubmits. No conclusion about the kernel itself yet.
- **Record:** full output saved in the project records (`hidden_files/fused-attention-122745-output.txt` + status JSON). GPU clock/power unavailable at start and end, reported in-band. Exact submitted script snapshotted in the project records.

### 27. Fused attention kernel — attempt 2: correctness PASS, library file #3 shipped — Dec 9, 2026

- **Job:** 20261209-123435-fused-attention (exit 0, ran 12:34:35–12:34:45; dual delta re-review PASS/PASS on the arch-gate fix)
- **What/why:** the rerun of test 26 with the fixed device gate (arch `gfx1010` or `gfx1010:<features>`). Our first hand-written HIP kernel for gfx1010: fused attention forward, compiled on the PC by hipcc from the gfx1010 venv's own ROCm tree (HIP 7.16.26332), loaded via ctypes.
- **Findings:**
  - **Correctness PASS on every shape:** 9 FP16 shapes + an FP32-out re-run (batch 1–2, heads 4–8, sequences to 512, head_dim 64/128, causal and non-causal, a qpos_offset=255 decode case) against an FP64 reference — worst cosine 0.99999888, worst rel RMS 0.000213, against bars of 0.999 / 0.01 stated up front.
  - **Speed, reported honestly:** the v1 kernel is 16–50× SLOWER than the unfused torch path at decode (fused 2.28–43.21 ms vs unfused 0.14–0.84 ms across skv 512–4096 × d 64/128; SDPA 0.19–0.96 ms). V1 was designed correctness-first — each thread redundantly recomputes scores with no shared memory or wave intrinsics — and the timing stage measured that cost instead of hiding it. No speed claim is made.
  - **Shipped:** module + DLL copied into the gfx1010 venv and SHA-verified; cataloged as library entry #3.
- **Verdict:** **FUSED ATTENTION CAN DO on gfx1010 — hand-written, correct, shipped.** The parity claim for fused attention is earned functionally; speed is future kernel work, with the v1 baseline now measured.
- **Record:** full output saved in the project records (`hidden_files/fused-attention-123435-output.txt` + status JSON; RESULT_JSON complete). GPU clock/power unavailable at start and end, reported in-band. Exact submitted script snapshotted in the project records.

---

## Still running / queued

From the rolling queue state file, as of the last recorded run (Dec 9, 2026, ~10:33 EST):

- **MTP sidecar bench (item 3b)** — DONE as blocked-with-reason (see test 12); its pivot, **item 3c (MTP fit-crash retry)**, is also DONE as blocked-with-reason (see test 13). The MTP route waits for a different llama.cpp build.
- **FSR-on-RDNA1 (item 4b)** — Stage 1 feasibility DONE: verdict **buildable by us** (see test 14). The item now expands into the gated Stage 2 build, starting with an OptiScaler force-enable test.
- **INT8 weight path (item 4c)** — turn test 11's proven rocBLAS route into a small importable module (INT8-quantized linear) for the gfx1010 venv; if its tests pass it ships as entry #1 in the project's own library catalog.
- **Second-seat serving smoke (item 5)** — serve the Qwen3.5-4B from the 5700 XT alone (Vulkan) and prove the card as an independent second servant.
- **Canary re-score (item 6)** — re-judge test 5's outputs by cosine + RMS-relative error instead of max elementwise error; report either way.
- **BF16 shim (item 7)** — a torch-level shim routing BF16 matmuls through FP16 on gfx1010 (BF16 itself returns rocblas status 2 on this card), shipped only if its correctness test passes.
- **Fused attention kernel for RDNA1 (item 8)** — a hand-written HIP kernel, correctness-tested against torch SDPA on the card, then timed against the unfused path.
- **Our own gfx1010 kernel library (item 9)** — feasibility first on building Tensile from source for gfx1010; if generation works, kernels per LLM shape, tuned and cataloged as our own library. If generation is a dead end, the fallback is hand-written kernels (item 8's route, extended), cataloged the same way.

---

*Notes on sources:*

*\* The speculative design note (test 6) set the Qwen3.5-4B aside as a different generation whose vocab match was "not guaranteed." The vocab probe (test 8) then measured it directly and found the vocab DOES match (248,320, same tokenizer) — the note's caution was reasonable before measurement; the measurement is what stands.*

*Compiled Dec 9, 2026, from the project's own records: the rolling queue state file, the overnight loop state file, the speculative-decoding design note, and the saved job outputs. Recovery pass Dec 9, 2026: the full outputs and exact submitted scripts for every Dec 8–9 job were pulled from the PC's Joe Link job store into `hidden_files/`, the missing tuning-sweep section (test 1b) was added, the environment fingerprint was recorded, and the INT8 results JSON was pulled. No number in this document comes from anywhere else. The one permanent gap: GPU clock/power states during the runs were never recorded (gap audit G-1).*

### 28. Fused INT4 GEMM kernel (hand-written, in-kernel unpack) — Dec 9, 2026

- **Job:** 20261209-124442-int4-fused-gemm (exit 0, ran 12:44:43–12:45:39; dual review PASS/PASS incl. the timed-region disclosure delta)
- **What/why:** item 9's first fallback build. Item 4e proved INT4 works emulated at 5.18–5.33 TOPS but pays 48.0–79.5 ms of host unpack per shape; this hand-written HIP kernel (hipcc, gfx1010 venv's ROCm tree) unpacks the nibbles in-kernel to attack that cost.
- **Findings:**
  - **Correctness EXACT:** max_abs_diff 0 vs the int64 reference over the INT4 values at 256³ and 320×4096×4096; pack roundtrip exact. Shipped as library entry #4 (module + DLL, SHA-verified).
  - **Speed, reported honestly — the fused kernel LOSES:** 0.103–0.105 TOPS at M=320–2048 (N=K=4096); end-to-end speedups vs the emulated route are 0.48× / 0.31× / 0.22× / 0.14× — the one-thread-per-element v1 kernel's own cost exceeds the host unpack it removes. The job's own verdict says so plainly.
- **Verdict:** **FUSED INT4 GEMM CAN DO on gfx1010 — exact and shipped; speed is future kernel work.** The emulated INT8-path route remains the fast INT4 route today.
- **Record:** full output saved in the project records (`hidden_files/int4-fused-gemm-124442-output.txt` + status JSON; RESULT_JSON complete). GPU clock/power unavailable at start and end, reported in-band. Exact submitted script snapshotted in the project records.

### 29. llama.cpp toolchain check (item 10, stage 1) — Dec 9, 2026

- **Job:** 20261209-125346-llama-cpp-toolchain-check (exit 0, ran 12:53:47–12:53:49; dual review PASS/PASS incl. the delta fixing 4 correctness defects)
- **What/why:** evidence-only check of whether this PC can build llama.cpp from source — the recorded pivot for the blocked MTP items 3b/3c, whose lemonade prebuilt crashes in its draft path.
- **Findings:**
  - **Vulkan build: NOT READY.** No Vulkan SDK anywhere probed (VULKAN_SDK unset, no C:\VulkanSDK root with Include\vulkan\vulkan.h + Lib\vulkan-1.lib) and no shader compiler (glslc / glslangValidator not found). The Vulkan backend cannot be configured until an SDK is installed.
  - **ROCm build: READY.** git 2.52.0, cmake, Ninja 1.13.2, VS 2022 Community + MSBuild 17.14.40 + cl.exe all verified by version probes; a system hipcc on PATH passes --version (HIP 7.2.26024) — the script's strict rule required a *system* hipcc, venv-only would not have counted. 24 cores; D: 610.3 GB free.
  - **No existing llama.cpp checkout** in the searched locations — the build job must clone upstream itself.
- **Verdict:** **ROCm-first is the buildable route; Vulkan waits on an SDK install.** Item 10's build script is being written for the ROCm backend; the MTP sidecar retry rides on its binaries.
- **Record:** full output saved in the project records (`hidden_files/llama-cpp-toolchain-check-125346-output.txt` + status JSON; the saved output is the agent's 20,000-char tail — verdict + RESULT_JSON complete inside it). GPU clock/power unavailable at start and end, reported in-band. Exact submitted script snapshotted in the project records.
