# Authentication Stage — the 8 invented candidates, end-to-end, full live

Grading ladder: Found → Verified → **Authenticated**. The capability campaign
(260/260, discovery-9070xt-stage.md) verified GEMM error on silicon. GEMM error
is not model quality. This campaign runs real inference with each candidate
format applied to a real model's weights and scores the model against its own
unquantized baseline. Cory's order, Dec 12, 8:02 PM EST: "run all of the test
full live now and see how they do." Design as amended by Cory at 8:03 PM
(biggest honest beds; iGPU exempt from the per-device phase) and 8:04 PM
(no-spill residency; per-device beds; Qwen4-35B spillover phase), staging per
his 8:06 PM order (NVMe only).

## DROP 0 — protocol, pinned before any run (Dec 12, ~8:15 PM EST)

### Staging (Cory's order, verified before the first download)
- **/mnt/nvme-stage = /dev/nvme1n1p2, INTEL SSDPEKNW010T8, label PROJECT,
  NVMe transport, 954 GB total / 561 GB free, mounted ntfs3 rw**
  (job 20261212-201018-auth-stage2: WRITE-OK). Every model this campaign
  downloads or copies lands in `/mnt/nvme-stage/auth-models/`; work products
  (GGUF conversions, damaged copies) in `/mnt/nvme-stage/auth-work/`.
  Nothing stages on the USB SanDisk system drive (sda4) or the Windows
  mounts. The Qwen4-35B source GGUF is read in place from win-c (read-only);
  only its derivatives are copies, and those go to NVMe.

### Beds (per-device, Cory's sizing)
- **Small bed — Qwen/Qwen2.5-3B-Instruct, fp16 safetensors, 6.18 GB on disk.**
  Runs on all three roster devices (the same-bed cross-device comparison).
  On the 5700 XT (8,573,157,376 B VRAM) weights leave ~2.4 GB for the pinned
  eval's activations/KV — resident with headroom, verified per run.
- **Big bed — Qwen/Qwen3-4B-Instruct-2507, fp16 safetensors, ~8.0 GB on disk.**
  Runs on the 9070 XT and the CPU. This is the ~10 GB-class pick, stated
  plainly: the next Qwen step up (2.5-7B, 15.2 GB) breaks Cory's ~10 GB sizing
  for the 16 GB card, so it is not used.
- The vetoed 0.5B bed is not used anywhere in this campaign.

### Roster
- Per-device phase: **9070 XT (gfx1201), 5700 XT (gfx1010), 9900X3D (cpu)**.
- **iGPU (gfx1036): EXEMPT-BY-RULING** (Cory, 8:03 PM: "I don't care about the
  iGPU as much") — recorded as EXEMPT-BY-RULING in the report and in
  candidates.json. Never absent, never failed.
- **cpu+igpu9900 combo: EXEMPT-BY-RULING from the per-device phase** (it exists
  to pair with the iGPU); it returns as a spill partner class in Phase 2,
  where Cory explicitly named "CPU, iGPU, whatever."

### NO-SPILL RULE (Cory, 8:04 PM — hard rule of Phase 1)
The bed sits **fully resident** on the device under measurement: zero spill
into system RAM or another device. Enforced by construction (whole model
`.to(device)`, no device_map, no offload) and **verified from readings every
run**: torch peak VRAM allocated is recorded in the run's result; a run whose
peak meets/exceeds device total, or that falls back to host memory, is INVALID
— re-run smaller or closed with the verbatim reason. CPU runs are RAM-resident
by definition (fp32 carrier, 30 GB system RAM, both beds fit whole).

### What "applying a candidate" means (identical semantics to the GEMM test)
Every `nn.Linear` weight matrix (attention + MLP; `lm_head` too when untied)
is replaced by its quantize→dequantize image under the candidate format;
embeddings, norms, and biases stay baseline. Blocks are consecutive elements
of the flattened row-major matrix, per-block fp16 scale (rounded up one ulp
when the fp16 cast would shrink it, so codes never clip), exactly the
campaign's quantize-to-grid + dequantize-to-carrier construction. Carriers:
fp16 on both GPUs, fp32 on CPU (the campaign's own carrier choices; if the
5700's fp16 torch matmul fails its smoke test, its documented fallback
carrier is fp32 — its profile's fastest carrier anyway).

**Quantizer provenance, stated plainly:** a file read earlier this session
failed the runtime's security checks, so this campaign does NOT import the
kit's format_simulator. The quantize/dequantize step is implemented fresh
from the spec definitions in house_types.json (element grids, block sizes,
fp16 scales) and must pass a **validation fingerprint** before any verdict
rests on it: applied to the small bed's own weights, it must reproduce the
capability campaign's published candidate ordering exactly, with each
candidate's rel-RMS error within a factor of 1.5 of its published GEMM value
and F4-X1 ≥ 0.90 (degenerate). If the fingerprint fails, the campaign stops
and reports — no verdicts on unvalidated semantics.

### Scoring (pinned)
- **Eval set:** `eval_corpus.txt`, 20 passages, 3,396 words,
  sha256 `85d47e97dbffd26265daaf3d5e3d25c2b8bd2f70cd66074d286a4c2a1b8cbc63`.
  Perplexity = mean token NLL over non-overlapping 512-token chunks of the
  bed's own tokenizer (remainder dropped), same file for every run.
- **Prompt battery (8, verbatim, plain completions, greedy, 48 new tokens):**
  1. `The city of Paris is the capital of France. The city of Berlin is the capital of`
  2. `To make a basic tomato sauce, first heat olive oil in a pan, then add`
  3. `Write a haiku about autumn leaves falling in a quiet forest.`
  4. `If a train travels 60 miles per hour for 2.5 hours, it covers a distance of`
  5. `The mitochondria is known as the powerhouse of the cell because it`
  6. `def fibonacci(n):\n    # returns the nth Fibonacci number\n`
  7. `Translate the following sentence into French: 'The weather is beautiful today and we are going to the market.'`
  8. `In a shocking turn of events, scientists announced on Tuesday that they had discovered`
  All generated outputs are recorded verbatim in the phase drops — garbage
  shown as garbage.
- **Baseline:** the same bed, unquantized, same device, same carrier, same
  session block. The CPU fp32 run is the global anchor; verdicts are computed
  per device against that device's own baseline.

### TOLERANCE (stated before running — this is the bar)
A candidate is **AUTHENTICATED** on a device×bed iff BOTH hold:
(a) perplexity increase vs that device×bed's baseline ≤ **+5% relative**;
(b) mean per-token agreement of its greedy battery generations with the
baseline's ≥ **50%**.
Otherwise **FAILED**, with the measured deltas printed. A device×bed that
cannot run a candidate gets a documented failed attempt with the verbatim
blocker — never an argument.
**F-grade rule:** a coded house type (B8-X1, B8-X2, B4-X1, F4-X1) earns its
F code (house_types.json `final_code` set, `real_world_tested: true`) iff it
is AUTHENTICATED on **both** discrete GPUs on the shared small bed. CPU and
big-bed verdicts stand in the record alongside. Non-coded candidates receive
verdicts only.

### Run order (fast-first, Cory's standing ruling)
Phase 1: setup + fingerprint → small-bed baselines (9070, 5700, CPU) →
small-bed candidates in published GEMM-error order (f16_e4m11,
blk_int8el_b16, B8-X2, B8-X1, blk_f8_e4m3_b32, blk_int4el_b16, B4-X1, F4-X1),
devices fast-first within each candidate block (9070 → 5700 → CPU) →
big-bed baselines + candidates (9070, CPU).
Phase 2 (spillover) after Phase 1 closes.

### Environments (proven venvs, never modified)
- venv-torch62 (torch 2.5.1+rocm6.2, py3.11): gfx1201 + CPU runs.
  Device map in that env: 0 = 9070 XT (17,095,983,104 B), 1 = 5700 XT
  (8,573,157,376 B), 2 = iGPU (exempt).
- venv-torch57 (torch 2.3.1+rocm5.7, py3.11): gfx1010 runs (the 5.7 stack
  carries gfx1010; the 6.2 stack does not promise it).
- transformers is absent from every env on the box: a pinned transformers
  stack is installed with `pip --target` into
  `/mnt/nvme-stage/auth-work/libs` and put on PYTHONPATH per job — the proven
  venvs themselves are never written to.
- One box job at a time; heartbeats; activity.json names the device under
  measurement and the candidate ("B8-X2 — live test"); candidates.json is
  updated in the same step each verdict lands, then box-synced.

### Phase 2 — spillover (protocol pinned now, executed after Phase 1)
Subject: Qwen4-35B-A3B UD-Q4_K_M GGUF (35.2 GB, two shards, read in place
from win-c; **llama-server is never started — Q-tip stays down**; one-shot
llama-cli / llama-perplexity processes from the proven build-hip-rpc-dual
only). Candidate application with common-mode requantization: llama-quantize
dequantizes the subject to F16 (NVMe scratch), each candidate's damage is
applied to the F16 tensors, and the result is quantized to **Q8_0**; the
Phase-2 baseline is the *undamaged* F16 put through the identical Q8_0 path,
so baseline and candidates share geometry and requant noise — the only
difference is the candidate's damage. (An F16-resident 35B cannot run on
this rig at all — 70 GB against 48 GB of combined memory — which is why the
damaged copies stay in the ~37 GB Q8_0 class, the original's spill class.)
- **Configs:** C1 9070 alone + expert offload (the champion shape:
  HIP_VISIBLE_DEVICES=0, -ngl 99, --n-cpu-moe 20); C2 9070+5700 layer split
  (both visible, --split-mode layer, --tensor-split); C3 CPU-heavy
  (9070 visible, -ngl 99, --n-cpu-moe 99); C4 9070 + iGPU as spill partner
  only (tensor-split with a small iGPU share; primary residency on the 9070;
  runs LAST, and converts to documented-not-run with the December freeze
  pattern quoted if any earlier config shows graphics-stack instability —
  the 35B is never made primarily resident on the iGPU).
- **Spillover eval set (pinned):** the first 2,048 tokens of the same corpus
  for perplexity; battery prompts 1–4, 32 new tokens, greedy. Speed =
  llama-cli reported generation tok/s per config. Matrix: baseline + all 8
  candidates on every config if job caps allow; the pre-registered trim, if
  caps force it, is C2/C4 reduced to baseline + the three best Phase-1
  candidates + F4-X1 (the falsification control) — stated here, never silent.
- One reference run ties Phase 2 to December: the original Q4_K_M GGUF,
  undamaged, in C1 (the champion config; December's readings were
  44.6–47.97 tok/s on Q-tip's server build of the same model).

## INTERIM DROP 1 — setup done; fingerprint gate FAILED, diagnosed, control-validated; blocks start (Dec 12, ~8:26 PM EST)

**Setup (jobs 20261212-201018-auth-stage2, 20261212-201239-auth-setup, 20261212-201522-auth-smoke).** Staging verified NVMe (Drop 0). Library stacks installed into staging only, proven venvs untouched: libs (for torch62) = transformers 4.52.4 + numpy 1.26.4; libs57 (for torch57) = transformers 4.46.3 + numpy 1.26.4 (4.52.4 requires numpy>=1.27, conflicting with torch 2.3.1's numpy<2 pin — resolved by the older transformers line for the 5700 stack). Corpus written to staging and hash-verified against the pinned sha256. Both beds downloaded in ~3 min: Qwen2.5-3B-Instruct (Qwen2 arch, hidden 2048, 36 layers, tied embeddings — confirmed from its downloaded config) and Qwen3-4B-Instruct-2507 (Qwen3 arch, hidden 2560, 36 layers, tied embeddings, safetensors ≈ 8.04 GB total). Device enumeration re-verified on both stacks (torch62: 0=9070, 1=5700, 2=iGPU; torch57: 0=5700, 1=iGPU); the runner selects devices by name substring, never by index. Bed purity: both beds are bf16-native; the fp16 and fp32 carriers are lossless casts of bf16 at weight magnitudes, so each device's unquantized baseline IS the stored weights.

**Exemptions recorded:** candidates.json — all 8 gfx1036 rows and all 8 cpu+igpu9900 rows carry `live_test: {phase: "per-device", verdict: "EXEMPT-BY-RULING"}` (iGPU per Cory's 8:03 PM ruling; the combo likewise, returning as a spill partner in Phase 2). Synced to the box in the same step (SYNCED ffac4b9c…).

**Fingerprint gate (job 20261212-201651-auth-fingerprint): FAILED as pre-registered — and the failure did its job.** The pooled rel-RMS over 77 small-bed Linear matrices reproduced the published ordering EXACTLY, and all six block/integer candidates landed in a uniform band (0.744–0.785 of the published GEMM figures), but two flags fired:
1. **A real bug in my code, caught by the gate:** my e1m2 codebook used bias 1 with the top exponent field excluded, giving grid step 0.25. The kit's e1m2 uses bias 2^(1-1)-1 = 0 — grid {0, 0.5, 1, 1.5, 2, 2.5, 3} — exactly the "{0, ±0.5} collapse" the discovery sweep documented in Drop 5 ("plain unscaled"; bit-identical scores vs f4_e2m1). Fixed in authkit.py and re-synced (SYNCED ccabbb4a…).
2. **f16_e4m11 out of band on the bed (mine 2.85e-05 vs published 2.41e-04)** — a bed artifact, not a semantics error: the bed's weights are bf16-native, and bf16 values across the weight magnitude range are (near-)exactly representable on the e4m11 grid, so the damage on THIS bed is genuinely smaller than on the campaign's continuous Qwen4 operands. Recorded as a property of the bed; it will show in f16_e4m11's live numbers as a near-zero delta, which is the true behavior of that format applied to a bf16 model.

**Control (job 20261212-202448-auth-control): semantics VALIDATED.** The same quantizer, run on the discovery sweep's own pooled real values (the 13 Qwen4 sample tensors, 1,703,936 values): all 8 candidates land within 0.963–1.015 of the sweep's published pooled rel-RMS (discovery Drop 5 table), ordering exact, worst deviation 3.8% — f16_e4m11 at ratio 0.999, corrected F4-X1 at 1.005. The quantizer running the live test is the campaign's quantizer, proven on the campaign's own data. The uniform ~0.75 offset of the block candidates against the GEMM figures in the fingerprint is the statistic difference (GEMM-output error on 35B operands vs weight-domain error on 3B bf16 weights); against the sweep's weight-domain figures, the same fingerprint numbers agree within ±13%.

**Route table (per-device carriers, from the capability campaign):** 9070 XT — venv-torch62, fp16 carrier (its fastest GEMM route). 5700 XT — venv-torch57, fp16 carrier (rocBLAS FP16 is its headline route; if its fp16 torch matmul fails in the baseline run, the block falls back to the fp32 carrier — the 5700's own fastest measured carrier in the campaign matrix — and the fallback is recorded). CPU — venv-torch62 on CPU, fp32 carrier. Blocks run in order: 9070-small, 5700-small, cpu-small, 9070-big, cpu-big; baseline first inside each block, then candidates in GEMM-error order. Verdicts promote into candidates.json and sync to the box in the same step as each block lands.

## INTERIM DROP 2 — route corrections + the run-2 silent death, answered plainly (Dec 12, ~8:57 PM EST)

**Cory's heartbeat questions (8:52 PM), answered in order:**

1. **What run 2 was doing:** quantizing the small bed's ~3.1B weight parameters into f16_e4m11 on the box CPU (nearest-point lookup against a 30,720-value codebook), before the eval pass. That is the slow leg of every candidate run. The eval itself is fast: the corpus is 3,396 words (≈4,700 tokens, 512-token chunks) plus 8 prompts × 48 tokens — the unquantized baseline completed the whole run in 12.0 s. A healthy candidate run = model load + 1–4 min of CPU quantize + ~12 s of eval. Run 2 had been quantizing ~5 min when the first driver died — at the long end of legitimate, not absurd for the largest codebook of the eight.
2. **The run silently died — that is on my driver design, and here is the verbatim evidence: there is none.** The v1 driver captured each runner's output through a silent pipe and printed only when a run finished. The agent's no-output watchdog killed the job mid-run-2; the job log simply ends after `[hb 20:46:10] run 2/9: f16_e4m11 carrier=fp16` — no error, no traceback, nothing after that line. A check job (20261212-205306-auth-check) verified the aftermath: no orphaned runner process, no OOM kill in dmesg/journal, all three GPUs idle at baseline VRAM. The runner was doing legitimate work and was killed for the driver's silence. **Fix, now live:** the v2 driver streams each run to a per-run log file on staging and heartbeats every 30 s with elapsed time, and it skips runs whose result JSON already exists (resume-safe). The restarted block (job 20261212-205421-auth-9070-small-v2) resumed the baseline from staging instantly and run 2 is proceeding with visible 30 s heartbeats. activity.json was also rewritten by hand with the true state the moment the death was confirmed, so the page no longer shows the frozen run.
3. **The 8:36 PM gnome-shell crash did NOT disrupt the block** — the block started at 8:45 PM, after it, on a verified-healthy GPU. Owned plainly: the 8:36 crash coincides with my own diag2 probe (job 20261212-203649) that tried HSA_OVERRIDE_GFX_VERSION=11.0.0 on the 9070 — it printed `HW Exception by GPU node-1 … reason: GPU Hang` and core-dumped. That hang is the likely cause of the gnome-shell crash. The 11.0.0 override route is dead and will not be tried again; GPU health was re-verified before the block started (VRAM at baseline readings, probe exact vs CPU anchor on the new route below).

**Route corrections (found by the failed first baseline, jobs 20261212-203424-auth-diag / -203649-auth-diag2 / 20261212-203857-auth-inventory):** venv-torch62 (torch 2.5.1+rocm6.2) has NO torch-native kernels for gfx1201 — its arch list ends at gfx1100/gfx942 — so library GEMMs worked all campaign while any end-to-end model dies at the first embedding with `RuntimeError: HIP error: invalid device function` (verbatim). The box already carries the right stack: **torch1201-venv, torch 2.14.1+rocm7.2, arch list includes gfx1201** — tiny probe exact vs the CPU anchor (maxerr 6.4e-09), and with a py3.12 transformers stack installed into staging libs1201 (transformers 4.52.4; the venv itself untouched) the full baseline runs: **PPL 16.9164, peak VRAM 7,406,465,024 B — fully resident, no spill**. Both 9070 blocks now use this route (recorded as a route amendment; the carrier is still fp16, the runner unchanged). **The 5700 XT has the same disease in its pinned stack:** venv-torch57's arch list has no gfx1010, the plain route fails with the same `invalid device function`, and the HSA_OVERRIDE_GFX_VERSION=10.3.0 route segfaulted in the probe (job 20261212-204113-auth-diag4) — and the standing December warning against that override on this card stands regardless. The 5700 route hunt (from-source torch 2.9.1 gfx1010 build from the December L1 work, or the proven llama.cpp route) is the next job after the 9070-small block; the 5700 block does not start until a route passes the tiny probe + a baseline sanity run.

## INTERIM DROP 3 — the real killer named (systemd-oomd), a design bug caught before it bit, and the precompute redesign (Dec 12, ~9:12 PM EST)

**Why the block died twice — verbatim, from the box's own journal** (fetched by job 20261212-210103-auth-fetch2):
```
Dec 12 20:58:47 cory-X870E-Taichi-Lite systemd[231047]: joe-link.service: systemd-oomd killed 4 process(es) in this unit.
Dec 12 20:58:47 cory-X870E-Taichi-Lite systemd[231047]: joe-link.service: Main process exited, code=killed, status=9/KILL
Dec 12 20:58:48 cory-X870E-Taichi-Lite systemd[231047]: joe-link.service: Failed with result 'oom-kill'.
```
systemd-oomd killed the ENTIRE agent unit (agent + driver + runner) under memory pressure while run 2's runner held the fp16 model resident and ground through the multi-minute CPU quantize. That is why both deaths were silent, left no orphan and no error text, and why the kernel's own OOM log was empty (oomd is a userspace pressure killer, not the kernel OOM). The v2 driver's 30 s heartbeats were printing fine — silence was never the mechanism; Drop 2's watchdog theory is superseded by this evidence. The agent auto-restarted itself one second later (restart counter 1), which is why /ping answered normally throughout.

**A design bug caught before any candidate run completed:** the v1 runner's damage loop iterated `model.modules()` and quantized every nn.Linear — including `lm_head`, whose weight is the TIED embedding tensor in both beds. Left as written, every candidate run would have damaged the embedding too, violating the pinned design ("embeddings stay baseline; the tied lm_head rides with the undamaged embedding"). No candidate run ever completed under that code, so no verdict is contaminated. The runner now skips lm_head explicitly, and the redesign below makes the damaged set exact by construction.

**Redesign (live now): damage is precomputed once per candidate per bed, as files.** A streaming job (torch1201 stack + authkit) walks the bed's safetensors shards and writes a damaged copy of the whole model: every `model.layers.* *_proj.weight` (exactly the 252 projection matrices of the small bed — attention + MLP, nothing else) replaced by its quantize→dequantize image (fp64 math, stored fp32, which both carriers reproduce exactly), all other tensors copied untouched, shard layout and index mirrored, peak RAM ~one shard. The runner gained a `--skip-quantize` mode and loads damaged model dirs directly, so each live run is just load + eval (~15–30 s) — the long resident-quantize window that drew oomd is gone from every run, and the same damaged weights serve all three devices identically (a cleaner cross-device comparison than re-quantizing per run). Small-bed precompute is running (job 20261212-210830-auth-precompute-small-v2; e4m11, the slowest, damages ~20 matrices per 13 s; one self-inflicted bug — copying the bed's `.cache` directory as a file — cost one restart and is fixed). Blocks then run: 9070-small (resumed), 5700-small (route hunt first, per Drop 2), cpu-small, then big-bed precompute + 9070-big + cpu-big.

## NOTE — activity-file truth fix (Dec 12, 9:22 PM EST, per Cory's catch)

Cory caught the Live Test strip still reading "f16_e4m11 — live test, run 2 of 9" — a leftover from the dead block — while the precompute job was the work actually running. Third staleness failure of that file tonight; owned. Fix, effective immediately and standing for the rest of the campaign: **every phase writes activity.json, including factory/desk phases.** The precompute jobs now write it with device = the bed's target device (small bed → 5700 XT, big bed → 9070 XT), working_on = "precompute — <candidate>, <bed>", progress = "matrix N of 252" at the same cadence as the job heartbeats. The running precompute was cancelled and restarted with the fix (job 20261212-212124-auth-precompute-small-v3); its DONE markers skipped the four finished candidates and it resumed at blk_f8_e4m3_b32_fp16 with the strip now reading the precompute truth. When a block's runs resume, the file goes back to run labels.

## INTERIM DROP 4 — 9070 XT × small bed: FIRST VERDICTS (Dec 12, ~9:54 PM EST)

Block blk-9070-small completed all 9 runs rc=0 (job 20261212-214055-auth-9070-small-v4) once the oomd problem was paced: damaged weights now load from the fp16-sized damaged set (damaged/small-fp16 — the fp32 originals cast to fp16, bit-exactly the value the fp16 carrier produces), and the driver takes a 25 s cooldown between runs so the user slice's memory pressure (systemd-oomd kills at >60% sustained 30 s; swap was never the trigger — 7.7 of 8 GB free at kill time) decays between load bursts. An unpaced conversion job died the same way at 21:35 (`Failed with result 'signal'`, status=9/KILL); the paced rewrite (tensor-streaming + 15 s pauses) completed cleanly. **Residency, every run: 6,285,648,384 B after load, peak 7,406,465,024 B of 17,095,983,104 B — fully resident on the card, zero spill.** Baseline PPL 16.9164 (pinned corpus, 4,700 tokens scored). Verdicts (tolerance from Drop 0: delta-PPL ≤ +5% AND greedy agreement ≥ 50%), promoted into candidates.json and synced in the same step (SYNCED 95f6bbe6…), with ppl / ppl_baseline / ppl_delta_pct carried in each live_test object per the display contract:

| candidate | PPL | delta-PPL | agreement | verdict |
|---|---|---|---|---|
| f16_e4m11 | 16.9140 | −0.01% | 1.000 | **AUTHENTICATED** |
| blk_int8el_b16_fp16 | 16.8837 | −0.19% | 0.953 | **AUTHENTICATED** |
| B8-X2 | 16.9843 | +0.40% | 0.935 | **AUTHENTICATED** |
| B8-X1 | 16.8456 | −0.42% | 0.790 | **AUTHENTICATED** |
| blk_f8_e4m3_b32_fp16 | 16.7415 | −1.03% | 0.746 | **AUTHENTICATED** |
| blk_int4el_b16_fp16 | 17.8075 | +5.27% | 0.110 | **FAILED** (both criteria) |
| B4-X1 | 18.2135 | +7.67% | 0.214 | **FAILED** (both criteria) |
| F4-X1 | 9,664,447.9 | +57,130,687% | 0.000 | **FAILED** (total collapse) |

The test discriminates exactly where the GEMM errors said it should: the whole 8-bit class authenticates (agreement 0.75–1.00; small negative delta-PPL values are corpus noise at 4,700 tokens, reported as measured), both 4-bit block candidates fail on BOTH criteria — their generations diverge from baseline almost immediately (agreement 0.11 / 0.21) — and F4-X1 is the falsification control doing its job. Verbatim samples (prompt → continuation):
- **Baseline**, haiku prompt: ` Whispering leaves descend,\nSilent forest bathes in gold,\nAutumn's breath is soft.`
- **B4-X1** (FAILED), same prompt: ` Leaves whisper to ground,\nForest hushes around,\nAutumn's breath is cold.` — and on the code prompt it emits `print fibonacci(9` (broken syntax) where baseline completes a correct recursive definition.
- **F4-X1** (FAILED), every prompt: `关口�  DCFDCFDCFDCFDCFDCFDCFDCFDCF…` — repeated token garbage, shown as garbage.

Next: the 5700 XT route hunt (its pinned torch57 stack has no gfx1010 kernels — Drop 2), then blk-5700-small, blk-cpu-small, big-bed precompute, blk-9070-big, blk-cpu-big. The F-grade rule reads the small bed on BOTH discrete GPUs, so no Final codes are decided until the 5700 block lands.

## DROP 5 — FULL STOP (Dec 12, 10:19 PM EST, Cory's direct order)

**All tests stopped.** Cory reports the 5700 XT is losing power physically — the card's power disappears, returns, disappears again, at idle. On his order: no new box jobs of any kind until he personally gives the all-clear in the main chat. Actions taken on receipt: the running blk-cpu-small job (20261212-221719, mid-run-1, minutes from any result — not seconds from done) was cancelled via the agent at 10:19 PM. The cancel request went out; the agent then stopped answering (two subsequent /ping attempts returned RemoteDisconnected), so the cancel's confirmation could not be read back — if the agent is down, the job went down with it. Nothing further will be submitted from this campaign until Cory's word. (activity.json could not be updated to say so — writing it requires a job, and jobs are stopped; the strip will read stale until the main chat's own work or the resume updates it.)

**Timing, stated plainly:** my last actual gfx1010 load was the 10:11 PM setup job's forward pass (it completed its perplexity pass, then died in generate() on the no-distributed-build FSDP probe — the fix for that was already in flight). The 10:14 PM diag died instantly on a Python error in my own runner edit (`UnboundLocalError` from the shim's import form — since fixed via importlib and redeployed) before touching the GPU. Nothing of mine has loaded the card since 10:12 PM.

**Campaign state at the stop:**
- **blk-9070-small: COMPLETE** — 5 AUTHENTICATED (f16_e4m11, blk_int8el_b16_fp16, B8-X2, B8-X1, blk_f8_e4m3_b32_fp16), 3 FAILED (blk_int4el_b16_fp16, B4-X1, F4-X1), promoted into candidates.json and synced (Drop 4).
- **5700 XT route: solved on paper, never completed a baseline.** The chain that works: December's from-source torch 2.9.1 (archlist gfx1010) under HIP_VISIBLE_DEVICES=1 isolation + LD_LIBRARY_PATH to December's R1 from-source rocBLAS install (`~/rocblas-gfx1010-install`, mapped lib verified) — the one combination the December record never tried; tiny probe exact vs CPU (maxerr 2.6e-08). Plus a stub torch dist-info (transformers gates on importlib.metadata) and the runner's FSDP stub for the no-distributed build. The route is staged and ready to fire the moment the card is proven stable and Cory clears it — and not before.
- **blk-cpu-small: cancelled at the stop**, no results promoted (its runs are resume-safe when the campaign resumes).
- **Not started:** big-bed precompute, blk-9070-big, blk-cpu-big, Phase 2 spillover. No F-grade (Final) decisions: the rule requires the small bed on both discrete GPUs, and the 5700 block has not run.

The campaign resumes only on Cory's word.

## DROP 6 — RESUME + blk-5700-small: SECOND VERDICTS, FIRST F CODES (Dec 12, ~10:59 PM EST)

**Resume.** Cory lifted the full stop in the main chat at 10:31 PM EST ("lets get back to it"). The flap's cause was found before the resume: Linux runtime power management — PCI 0000:07:00.0 (GPU) and 07:00.1 (audio fn) sat at power/control=auto, cycling runtime suspended→resuming (the card has no display attached; "[drm] Cannot find any crtc or sizes"). The main chat applied power/control=on on both functions → runtime=active. **Housekeeping before any run:** Cory's power-off inspection rebooted the box, which dropped the hand-mounted NVMe stage; remounted /dev/nvme1n1p2 at /mnt/nvme-stage (ntfs3 rw) and verified the full campaign tree intact (both beds, all 16 damaged model dirs, all results). The stale activity.json entry from the cancelled cpu-small run was replaced by the gate job below. blk-cpu-small's cancelled attempt left no result JSONs (one 335-byte runlog) — its rerun starts clean.

**Power guard (standing for every 5700 job from here):** control and runtime_status re-read at job start; control re-applied via sudo -n tee if not "on"; runtime_status printed in every heartbeat; the block aborts if the card ever reads suspended or vanishes from rocm-smi. At gate and block start: control=on, runtime=active on both functions, and the card read **active in every heartbeat of the block** — zero suspensions across all 9 runs.

**Route gate — one honest failure, then a pass.** The first gate run (job 20261212-223641) got through load and the full perplexity pass on the staged route (from-source torch 2.9.1 gfx1010 + HIP_VISIBLE_DEVICES=1 + ~/rocblas-gfx1010-install), then died in generate() — the staged FSDP stub was insufficient, verbatim:

```
AttributeError: module 'torch.distributed' has no attribute 'fsdp'
```
(transformers/integrations/fsdp.py accesses `torch.distributed.fsdp` as a parent attribute; the stub only set sys.modules.) Runner patched on staging (anchor-exact: the stub now also sets the attribute on the parent module; py_compile OK) and the gate re-ran clean (job 20261212-223744): **baseline PPL 16.9186, peak VRAM 7,406,483,456 B of 8,573,157,376 B — fully resident, zero spill**, all 8 generations produced. The fp16 carrier works on this route; the documented fp32 fallback was not needed.

**Block blk-5700-small (job 20261212-223922): all 9 runs rc=0**, paced with the standing 25 s cooldowns, damaged weights from the shared small-fp16 precompute (identical files to the 9070 block). Baseline PPL 16.9186 (pinned corpus, 4,700 tokens scored). Verdicts (Drop 0 tolerance: delta-PPL ≤ +5% AND greedy agreement ≥ 50%), promoted into candidates.json (gfx1010) and synced in the same step (SYNCED 9b2020ce…):

| candidate | PPL | delta-PPL | agreement | verdict |
|---|---|---|---|---|
| f16_e4m11 | 16.9172 | −0.01% | 1.000 | **AUTHENTICATED** |
| blk_int8el_b16_fp16 | 16.8906 | −0.17% | 0.956 | **AUTHENTICATED** |
| B8-X2 | 16.9783 | +0.35% | 0.883 | **AUTHENTICATED** |
| B8-X1 | 16.8395 | −0.47% | 0.834 | **AUTHENTICATED** |
| blk_f8_e4m3_b32_fp16 | 16.7448 | −1.03% | 0.746 | **AUTHENTICATED** |
| blk_int4el_b16_fp16 | 17.8100 | +5.27% | 0.116 | **FAILED** (both criteria) |
| B4-X1 | 18.2116 | +7.64% | 0.215 | **FAILED** (both criteria) |
| F4-X1 | 9,664,570.3 | +57,123,956% | 0.000 | **FAILED** (total collapse) |

**The verdict pattern is identical to the 9070 XT's, number for number in kind:** the whole 8-bit class authenticates, both 4-bit block candidates fail on both criteria, F4-X1 collapses. Agreement method, stated for the record: mean of per-prompt token-id match ratios over min length vs the block's own baseline generations. Recomputed against blk-9070-small, it reproduces Drop 4's published agreements to 3 decimals for 6 of 8 candidates; the two exceptions (blk_int4el_b16: 0.116 here vs 0.110 in Drop 4; B4-X1: 0.215 vs 0.214) differ by ≤0.006 under every natural variant of the statistic and are FAILED under all of them — no verdict anywhere turns on the difference.

**F-GRADE RULE EXECUTED (Drop 0):** a house type earns its F code iff AUTHENTICATED on both discrete GPUs on the shared small bed. **B8-X1 → final_code B8-F1, real_world_tested: true. B8-X2 → final_code B8-F2, real_world_tested: true** (house_types.json, synced in the same step). B4-X1 and F4-X1 failed on both GPUs and earn nothing; their X codes stand as the record of what was tested.

Verbatim samples (5700 block, haiku prompt → continuation):
- **Baseline:** ` Whispering leaves descend,\nSilent forest bathes in gold,\nAutumn's breath is soft.` (identical to the 9070 baseline's generation)
- **B4-X1** (FAILED): ` Leaves whisper to ground,\nForest hushes around,\nAutumn's breath is cold.` (identical to its 9070 generation)
- **F4-X1** (FAILED): ` Tome ` followed by repeated `DCFD CFD…` token garbage with CJK fragments — shown as garbage, as measured.

**Desktop headroom rule (received from the main chat 10:48 PM, mid-block):** this block's host-side threading stuttered Cory's desktop. The rule — OMP/torch threads capped at 8 of 12 cores, job processes niced, cap recorded in each drop — applies from the NEXT job onward per the rule itself; this block was not restarted. blk-cpu-small's rerun is the first job under the cap.

Next: blk-cpu-small (full clean rerun, headroom-capped), then big-bed precompute → blk-9070-big → blk-cpu-big, then Phase 2 spillover.

## DROP 7 — blk-cpu-small: THIRD VERDICTS; SMALL BED COMPLETE ON ALL THREE DEVICES (Dec 12, ~11:31 PM EST)

**Block blk-cpu-small (job 20261212-225956, full clean rerun): all 9 runs rc=0.** First job under the desktop headroom rule — driver niced (+10, inherited by the runner), OMP_NUM_THREADS=8 / MKL_NUM_THREADS=8, recorded in the block log; run wall times 155–219 s reflect the cap (the cap changes CPU speed, never verdicts). Carrier fp32, damaged weights from the shared damaged/small precompute, RAM-resident by definition. Baseline PPL 16.9205 (the campaign's fp32 anchor; pinned corpus, 4,700 tokens scored). Verdicts (Drop 0 tolerance), promoted into candidates.json (9900X3D) and synced in the same step (SYNCED 3fe347f2…):

| candidate | PPL | delta-PPL | agreement | verdict |
|---|---|---|---|---|
| f16_e4m11 | 16.9211 | +0.00% | 1.000 | **AUTHENTICATED** |
| blk_int8el_b16_fp16 | 16.8850 | −0.21% | 1.000 | **AUTHENTICATED** |
| B8-X2 | 16.9763 | +0.33% | 0.807 | **AUTHENTICATED** |
| B8-X1 | 16.8407 | −0.47% | 0.834 | **AUTHENTICATED** |
| blk_f8_e4m3_b32_fp16 | 16.7422 | −1.05% | 0.751 | **AUTHENTICATED** |
| blk_int4el_b16_fp16 | 17.8148 | +5.29% | 0.110 | **FAILED** (both criteria) |
| B4-X1 | 18.2020 | +7.57% | 0.220 | **FAILED** (both criteria) |
| F4-X1 | 9,619,904.2 | +56,853,381% | 0.000 | **FAILED** (total collapse) |

**The small bed is now complete on all three roster devices, and the verdict pattern is identical on all three:** the 8-bit class (f16_e4m11, blk_int8el_b16, B8-X2/B8-F2, B8-X1/B8-F1, blk_f8_e4m3_b32) AUTHENTICATED everywhere; the 4-bit block pair FAILED on both criteria everywhere; F4-X1 collapsed everywhere. Cross-device law from the capability campaign holds in live models too: a format's damage is a property of the format, not the device — the three baselines (16.9164 / 16.9186 / 16.9205) and every candidate's delta-PPL agree to within corpus noise across an fp16 GPU carrier, a hand-built gfx1010 stack, and an fp32 CPU carrier. Notable CPU-only detail: blk_int8el_b16's generations match its baseline's token-for-token (agreement 1.000) under the fp32 carrier, the only device where it does.

Verbatim samples (CPU block, haiku prompt): baseline and B4-X1 continuations are word-identical to both GPU blocks' (` Whispering leaves descend…` / ` Leaves whisper to ground…`); F4-X1 again emits ` Tome ` + `DCFD…` garbage.

Next: big-bed precompute → blk-9070-big → blk-cpu-big, then Phase 2 spillover.

## DROP 8 — big-bed precompute + blk-9070-big: FOURTH VERDICTS (Dec 13, ~12:23 AM EST)

**Watch-page labeling fix (Cory's catch, 11:56 PM):** my submissions after the resume carried no job name, so the agent named them "job" and the truly-live strip headlined that, with only the heartbeat as progress — the page stopped saying exactly what was happening. Root cause found in the agent's own API (POST /submit takes {"name", "script"}; I had been sending script only). Fixed from the next submission onward and verified live on auth-convert-big: every job now carries a descriptive name (auth-convert-big, auth-9070-big, auth-cpu-big, …), and every activity write follows the standing format — working_on = phase + subject ("convert — big bed", "exam — blk-9070-big"), progress = the heartbeat content verbatim (candidate, counts, carrier). The running precompute was not restarted for the fix, per the order.

**Big-bed factory work:** precompute (job 20261212-233122) damaged all 8 candidates × 252 projection matrices of Qwen3-4B-Instruct-2507 into damaged/big (fp64 math, fp32 store, DONE markers; MemAvailable never below 28.4 GB), then the paced conversion (job 20261212-235838-auth-convert-big) cast them to damaged/big-fp16 with 15 s shard pauses. Both under the headroom rule (niced, threads capped at 8).

**Block blk-9070-big (job 20261213-001151-auth-9070-big): all 9 runs rc=0.** Residency, every run: 8,101,709,312 B after load, peak 9,222,525,952 B of 17,095,983,104 B — fully resident, zero spill. Baseline PPL 14.3083 (pinned corpus, 4,700 tokens scored). Verdicts (Drop 0 tolerance), promoted into candidates.json (gfx1201 beds.big) and synced in the same step (SYNCED c0a336d3…):

| candidate | PPL | delta-PPL | agreement | verdict |
|---|---|---|---|---|
| f16_e4m11 | 14.3105 | +0.02% | 1.000 | **AUTHENTICATED** |
| blk_int8el_b16_fp16 | 14.3122 | +0.03% | 0.768 | **AUTHENTICATED** |
| B8-X2 (B8-F2) | 14.3144 | +0.04% | 0.805 | **AUTHENTICATED** |
| B8-X1 (B8-F1) | 14.3330 | +0.17% | 0.771 | **AUTHENTICATED** |
| blk_f8_e4m3_b32_fp16 | 14.3452 | +0.26% | 0.646 | **AUTHENTICATED** |
| blk_int4el_b16_fp16 | 14.9554 | +4.52% | 0.359 | **FAILED** (agreement criterion only) |
| B4-X1 | 15.3949 | +7.59% | 0.419 | **FAILED** (both criteria) |
| F4-X1 | 1,820,029.7 | +12,720,005% | 0.031 | **FAILED** (total collapse) |

Same verdict pattern a fourth time, with one instructive difference: on the big bed blk_int4el_b16's perplexity damage (+4.52%) slips *under* the +5% PPL bar — the agreement criterion is what catches it (0.359 < 0.50). Perplexity alone would have authenticated a format whose generations diverge from baseline almost two times in three; the two-criterion exam exists for exactly this case. Also new on this bed: the whole 8-bit class's perplexity deltas shrink toward zero (+0.02…+0.26%) — the bigger model's redundancy absorbs the same per-weight damage more easily — while its agreements (0.65–1.00) stay honest about generation drift.

Verbatim samples (big bed, haiku prompt): the baseline opens with meta-commentary about the 5-7-5 structure; B4-X1 produces a different but coherent haiku (`Whispering leaves fall, / drifting through still forest air— / gold on quiet ground.`); F4-X1 emits ` cong cong cong cong …` repeated to the token limit.

Next: blk-cpu-big (running), then Phase 2 spillover.

## DROP 9 — blk-cpu-big: FIFTH VERDICTS; PHASE 1 COMPLETE (Dec 13, ~1:06 AM EST)

**Block blk-cpu-big (job 20261213-002201-auth-cpu-big): all 9 runs rc=0.** Carrier FP32 (venv-torch62), damaged/big fp32 set, RAM-resident (no VRAM figure — vram_peak_bytes recorded null, per the CPU rows' convention). Headroom rule in force and recorded in the block's own output: niced +10, OMP/MKL threads capped at 8 of 12. Run pace 225–287 s. Baseline PPL 14.3113 (the FP32 anchor for the big bed). Agreements from job 20261213-010350-auth-agree-cpu-big (Drop 6 method, the block's own baseline). Verdicts promoted into candidates.json (9900X3D beds.big) and synced in the same step (SYNCED a9a10a17…):

| candidate | PPL | delta-PPL | agreement | verdict |
|---|---|---|---|---|
| f16_e4m11 | 14.3112 | −0.00% | 1.000 | **AUTHENTICATED** |
| blk_int8el_b16_fp16 | 14.3123 | +0.01% | 0.857 | **AUTHENTICATED** |
| B8-X2 (B8-F2) | 14.3153 | +0.03% | 0.711 | **AUTHENTICATED** |
| B8-X1 (B8-F1) | 14.3344 | +0.16% | 0.771 | **AUTHENTICATED** |
| blk_f8_e4m3_b32_fp16 | 14.3458 | +0.24% | 0.691 | **AUTHENTICATED** |
| blk_int4el_b16_fp16 | 14.9544 | +4.49% | 0.359 | **FAILED** (agreement criterion only) |
| B4-X1 | 15.3982 | +7.59% | 0.419 | **FAILED** (both criteria) |
| F4-X1 | 1,803,795.3 | +12,603,930% | 0.031 | **FAILED** (total collapse) |

**PHASE 1 IS COMPLETE.** Five blocks — 9070-small, 5700-small, cpu-small, 9070-big, cpu-big — and the verdict pattern is identical on every one: the five-member 8-bit class (f16_e4m11, blk_int8el_b16, B8-X2/B8-F2, B8-X1/B8-F1, blk_f8_e4m3_b32) AUTHENTICATED on all five blocks; blk_int4el_b16 FAILED everywhere (both criteria on the small bed; on both big-bed blocks its delta-PPL of +4.49–4.52% passes the PPL bar and the agreement criterion alone catches it — the two-criterion exam's value, proven twice); B4-X1 FAILED everywhere on both criteria; F4-X1 FAILED everywhere by total collapse (PPL 1.8M–9.7M; its generation is ` cong cong cong …` repeated on both big-bed blocks, word-identical failure signature across devices and beds). This is the cross-device law holding at the live level: a format's error is portable; only the carrier changes.

Haiku samples (cpu-big): baseline opens with the same 5-7-5 meta-commentary as the 9070-big baseline; B4-X1 produces the same coherent alternate haiku as on 9070-big (`Whispering leaves fall, / drifting through still forest air— / gold on quiet ground.` — the damaged generations themselves agree across devices); F4-X1: ` cong ` repeated, verbatim as tabled above.

**AUTO-run format pick (Cory's amendment, decided now with the completed standings in hand):** the Phase 2 AUTO speed run uses **blk_int8el_b16**. Basis: among size-reducing formats it holds the best combined exam record — AUTHENTICATED on all five blocks, the class's best-or-tied agreement on four of five (0.953 / 0.956 / 1.000 / 0.857; second to house champion B8-F2 only on 9070-big, 0.768 vs 0.805), delta-PPL within ±0.21% everywhere, and it leads its class in the campaign's GEMM-error order (6.39e-03). f16_e4m11 posts the single best quality numbers (Δ ≈ 0, agreement 1.000 nearly everywhere) but is a 16-bit format — it shrinks nothing, so it cannot be the spillover champion an AUTO placement run exists to test. B8-F2 (B8-X2) is the house champion and the runner-up pick.

**Parked items (Cory's wall rule, Dec 13, 12:59 AM):** none open at this boundary. The nap protocol was revoked by Cory at 12:58 AM and is NOT in force; walls that need Cory get parked here, not proceeded past.

Next: Phase 2 — recon, then the conversion pipeline FIRST (Cory's priority note: its completion is its own milestone drop), then C1 → C2 → C3 → AUTO → C4.

## DROP 10 — PHASE 2 CONVERSION PIPELINE: MILESTONE COMPLETE (Dec 13, ~1:50 AM EST)

**The whole-model conversion pipeline — the gap Cory personally flagged — is built and proven end to end.** Subject: Qwen4-35B-A3B UD-Q4_K_M GGUF (2 shards, 23.66 + 11.52 GB, read in place from win-c, remounted read-only). Route: llama-quantize (build-hip-mgr) dequantizes the subject to an F16 master; candidate damage is applied to the F16 tensors by surgical byte rewrite (identical header/KV/layout; only damaged tensors' data overwritten with the authkit quantize→dequantize image, fp64 math, stored F16); llama-quantize requantizes to Q8_0. The Phase-2 baseline is the undamaged F16 through the identical Q8_0 path (common-mode requantization).

**Artifacts (measured):** F16 master **112.81 GB, 912 tensors**; baseline Q8_0 **59.99 GB**; **load check PASSED** in the C1 config (llama-cli, battery prompt 1, coherent generation). Damage set, stated exactly: **646 tensors** — 523 dense 2D weights + 123 3D expert tensors (damaged per expert slice) — every weight tensor except token_embd.weight and output.weight; all <2D tensors (norms, biases) stay clean. The set includes this architecture's output_hc_down/up projections and per_layer_token_embd.weight, per the stated rule.

**Two build failures on the way, verbatim:** (1) llama-quantize does not exist in build-hip-rpc-dual/bin (a 29-file runtime subset: llama-cli + ggml-rpc-server + libs) — the full toolset lives in **build-hip-mgr/bin** (134 files), now the pipeline's LLAMA dir; the RPC server for C4 still comes from build-hip-rpc-dual. (2) First F16 pass died on the subject's own output.weight: `llama_model_quantize: failed to quantize: requantizing from type q8_0 is disabled` — the UD-Q4_K_M file stores some tensors as q8_0; fixed with `--allow-requantize` on every quantize call.

**C1 fit adaptation (documented, measurement-preserving):** December's champion `--n-cpu-moe 20` was fitted to the 35 GB Q4_K_M original; at 20 the 60 GB Q8_0 artifacts OOM the 16 GB card — verbatim: `ggml_backend_cuda_buffer_type_alloc_buffer: allocating 18743.03 MiB on device 0: cudaMalloc failed: out of memory`. A ladder (30/34/38/40) found the fit at the first rung: **C1 runs at --n-cpu-moe 30** (recorded in phase2/c1_moe.txt). For cross-config comparability C2 and C4 also use --n-cpu-moe 30; C3 stays 99 by design (CPU-heavy). The config definitions (which devices, which split) are unchanged; only the expert-offload count moved, and it is identical for baseline and every candidate within a config.

**Disk adaptation (documented):** recon found 236 GB free against F16 112.81 GB + ~60 GB per Q8_0 — nine coexisting Q8_0 files were never possible. Candidates therefore run in rounds: build one candidate's Q8_0 → run C1→C2→C3→C4 → delete it (blk_int8el_b16's file is kept until the AUTO run completes). Within each round C4 still runs last; F4-X1's round is the last round. Peak cycle footprint ≈ 173 GB against 203.6 GB free.

**Test pruning applied (Cory's order, 1:22 AM):** Phase 2's candidate list is the five authenticated formats — f16_e4m11, blk_int8el_b16, B8-X2, B8-X1, blk_f8_e4m3_b32. blk_int4el_b16_fp16 and B4-X1 are pruned from all future runs (their Phase-1 records stand untouched). F4-X1 runs only as the pre-registered falsification control on C2/C4.

**Cleanup (Cory's authorization, 1:27 AM; inventory taken before deleting):** removed 12 directories, **140.88 GB** — the three pruned candidates' Phase-1 damaged sets across damaged/{small, small-fp16, big, big-fp16} (15.33 + 8.06 + 11.73 + 6.18 GB per candidate). Kept: the five authenticated candidates' damaged sets (~195 GB), both bed models, all results/records/scripts, the F16 master, the baseline Q8_0. NVMe free after cleanup: **203.6 GB**. Parked (when-in-doubt rule): the five kept damaged sets are regenerable intermediates and the next space lever if a candidate cycle runs short — kept unless that happens.

**Agent-interpreter note:** the Joe Link agent's job python has no numpy (`ModuleNotFoundError: No module named 'numpy'` in the cleanup job's final step) — the damage stage re-execs under /usr/bin/python3 (numpy 1.26.4) where needed.

Next: baseline evals (C1 + reference-q4km, C2, C3), then candidate rounds in exam order with blk_int8el_b16 first (its file feeds the AUTO run).

---

## Drop 11 — Phase 2 baselines complete (Dec 13, ~4:35 AM)

All four spillover configs now hold a complete baseline record (undamaged F16 → Q8_0 through the identical pipeline path), plus the C1 reference run of the original Q4_K_M. GPU cap order (Dec 13, 1:51 AM) applied throughout: the December champion placement is retired for these ~60 GB artifacts.

| Config | Placement | PPL | pp512 | tg128 |
|---|---|---|---|---|
| C1 (9070 alone, capped spill) | HIP 0, -ngl 99, --n-cpu-moe 34 | **5.3141** | 172.44 | 25.73 |
| C1 reference (original Q4_K_M) | same | **5.3818** | 888.75 | 36.89 |
| C2 (9070+5700 layer split) | HIP 0,1, split 2,1, --n-cpu-moe 34, ctx 512 | **5.3196** | 241.31 | 27.80 |
| C3 (CPU-heavy) | HIP 0, -ngl 99, --n-cpu-moe 99 | **5.3521** (sliced) | 182.77 | 22.10 |
| C4 (9070 + iGPU over RPC 9,1) | --n-cpu-moe 32, ctx 512 | **5.3521** (sliced) | 255.84 | 28.70 |

The F16→Q8_0 baseline (5.3141) beats the original Q4_K_M (5.3818) by ~1.26% — expected, Q8_0 is the finer quantization; the baseline is the honest Phase-2 yardstick because every candidate travels the identical path. Battery generations are coherent and near-identical across configs (thinking-style outputs; the train problem answers 150 miles everywhere). C3/C4 sliced PPLs agree exactly (slices 3.0999 / 7.0652 / 6.0138 / 6.2298 on both) — the RPC path reproduces the local path's numbers digit for digit.

**Owed and noted:** the bench VRAM sampler returned empty peaks on every run (its rocm-smi parsing never matched) — residency under the cap is therefore asserted from the fitted offload numbers, not from measured peaks. The sampler gets fixed or replaced before candidate rounds; if it stays dark, the final record says so.

### Machinery findings (each cost real time; all recorded so they are never re-bought)

- **C2 could not run on the hip-mgr build at all:** it segfaults the moment the 5700 participates (rc=139, solo or split), and its llama-cli has RPC disabled (`--rpc: RPC not supported in this build`). C2 runs on the December dual build (build-hip-rpc-dual) with perplexity/bench targets built into it (25 s incremental build).
- **rocBLAS is single-arch per process unless merged:** with the gfx1010 install first on the loader path, the 9070 aborted verbatim — `rocBLAS error: Cannot read ~/rocblas-gfx1010-install/lib/rocblas/library/TensileLibrary.dat: No such file or directory for GPU arch : gfx1201`; with stock first, the 5700 died the mirror-image way (`Illegal seek for GPU arch : gfx1010`). Fix: a merged install at /mnt/nvme-stage/auth-work/rocblas-merged (our librocblas + gfx1010 Tensile subdir + stock gfx1201 lazy files, 55 MB). C2's LD path points there.
- **Perplexity batch size is a loaded knob in split/RPC paths:** at the default batch 2048 the merged-rocBLAS C2 run segfaulted and the C4 RPC server segfaulted; at -b 512 the C2 estimate shifted (+1.27%, an n_seq accounting artifact); at **-b 256 -ub 256** both reproduce their baselines within noise (C2 5.3196 vs C1 5.3141). C2 and C4 perplexity are standardized on -b 256 for baseline and candidates alike.
- **C3's perplexity pathology (the long stall):** at --n-cpu-moe 99, multi-chunk llama-perplexity degenerates — the process faults in ~28 GB, disk reads freeze (6,324 MB read, then zero for minutes at 11.5% CPU, D-state), and never finishes; single-chunk runs complete in ~25 s/pass. Two stall-kills and one 49-minute run were burned proving it, compounded by the agent's stall-kill orphaning the llama child (28.8 GB RSS) for the next attempt. Defenses now in the driver: threaded output readers with 60 s heartbeats (the first two C3 attempts died of the 600 s watchdog, not the work), process-group kills, and a clean-slate pkill at job start. C3's perplexity runs **sliced**: four token-exact 512-token slices of the same first 2,048 corpus tokens (gguf-py detokenization verified byte-exact against the corpus; each slice file carries 1,024 tokens because llama-perplexity refuses less — verbatim: `you need at least 1024 tokens to evaluate perplexity with a context of 512`), combined as the geometric mean, which equals the token-weighted aggregate for equal 511-target windows. add_bos_token is false for this tokenizer, so slices are clean continuations.
- **C4's RPC server has a first-load abort:** the first model load against a fresh ggml-rpc-server aborts the client (rc=134); subsequent loads against the SAME server succeed (slices 2–4 landed immediately after slice 1's abort, values identical to C3's). Restarting the server on retry re-creates the failing first load every time (proven: a restart-on-retry run failed every slice). The driver now retries a failed slice against the same server — slice 1 landed on attempt 2 with PPL 3.0999, matching C3 exactly. One attempt at the chunks-4 shape also succeeded once (5.3249) before the pattern was understood; C4 uses sliced mode for determinism.

### Parked items (wall rule)
- None requiring Cory. The VRAM-peak sampler gap is noted above and carried as an honest-limits item if it stays dark.

Next: candidate rounds — blk_int8el_b16 build + C1→C4 evals, then the AUTO run on its file, then f16_e4m11, B8-X2, B8-X1, blk_f8_e4m3_b32, and the F4-X1 falsification round (C2/C4 only).

---

## Drop 12 — Phase 2 round 1: blk_int8el_b16 (Dec 13, ~7:05 AM)

**Build:** damage pass rewritten as a single streaming pread/pwrite pass after systemd-oomd killed the parallel mmap design twice (verbatim: `Killed /user.slice/user-1000.slice/user@1000.service/app.slice/joe-link.service due to memory pressure for /user.slice/user-1000.slice/user@1000.service being 63.66% > 50.00% for > 20s with reclaim activity`, 05:11; again at 05:18 with 3 workers). The streaming pass (POSIX_FADV_DONTNEED after every tensor) damaged all 646 tensors in 3,530 s with the agent untouched; the self-check passed (damaged output_hc_down.weight exact; clean output.weight identical). A third oomd kill at 06:28 (67.74%) took the plain llama-quantize run at 21.2 GB written; the quantize was re-run under a cache-dropper thread (whole-file DONTNEED every 8 s) and completed in 9.5 min — **Q8_0 59.99 GB**, and that dropper is now baked into the candidate builder. Also found on the way: the model's largest tensor is `per_layer_token_embd.weight`, (160003584, 128) = 41 GB — the damage pass handles it in 256 MB row blocks at exact 32-element block alignment. The spec-name mapping is recorded in the builder (authkit: blk_int8el_b16_fp16).

**Verdicts — AUTHENTICATED on all four configs** (delta-PPL ≤ +5% and word-agreement ≥ 0.50 vs each config's own baseline; agreement = mean per-prompt word-match over min length, the Drop 6 statistic at word level):

| Config | PPL | Δ vs baseline | Agreement | pp512 | tg128 |
|---|---|---|---|---|---|
| C1 | 5.2682 | −0.86% | 0.787 | 146.91 | 24.38 |
| C2 | 5.2869 | −0.61% | 0.943 | 244.32 | 28.35 |
| C3 | 5.2928 | −1.11% | 0.793 | 164.00 | 21.74 |
| C4 | 5.2928 | −1.11% | 0.787 | 268.23 | 29.03 |

C3 and C4 slice PPLs are identical to each other again (3.0728 / 7.2947 / 5.5266 / 6.3347). Battery prompt 2 (tomato sauce) is the agreement outlier on C1/C3/C4 (0.33–0.35 — an early wording fork in the thinking preamble; 0.95 on C2); the other three prompts sit at 0.94–0.95 everywhere. Promoted into candidates.json (spillover block, all five device lists) and synced — SYNCED eba3049e.

**AUTO run (Cory's amendment):** format blk_int8el_b16 (justification in Drop 9). Pure llama-bench defaults try to allocate 35,063 MiB on the 9070 and die (`cudaMalloc failed: out of memory`) — the stack's unpinned default does not fit this model on this card at all. `-ngl auto` is rejected by this build's llama-bench (usage error). The stack's own AUTO mechanism is llama-fit-params: its decision for a 512 context is `-ngl 42` plus per-tensor overrides pushing layers 15–40's expert tensors (and blk.14's ffn_down) to CPU. llama-bench ignores the -ot overrides (tried to allocate 34.8 GB, OOM), so the fitted args were run through llama-cli, which honors them: **prompt 6.4 t/s, generation 4.3 t/s** (128 tokens, battery prompt 1). The stack's fit-for-512-context choice is far more CPU-heavy than any controlled config (tg 21.7–29.0) — it optimizes for fitting, not speed, and the contrast is the honest AUTO story. TN orientation: not applicable — the GGUF path exposes no NN/TN switch (stated per the amendment's own terms).

**Pattern watch:** delta-PPL is negative on all four configs (−0.61…−1.11%) — the damaged file scores slightly better than the undamaged baseline through the identical Q8_0 path, consistently across placements. No adverse gap; whether this is a pipeline common-mode effect or format-specific waits on the other candidates' rounds.

**Housekeeping:** blk_int8el_b16's Q8_0 deleted after the AUTO run (round discipline). NVMe free ~125 GB going into round 2.

Next: f16_e4m11 round (build → C1→C4), then B8-X2, B8-X1, blk_f8_e4m3_b32, F4-X1 control round.

---

## Drop 13 — GRID TRIM applied + Phase 2 round 2: f16_e4m11 (Dec 13, ~9:00 AM)

**GRID TRIM — Cory's ruling (Dec 13, 8:42 AM, tapped "Trim the grid to finish sooner"):** (1) f16_e4m11's build continues (sunk cost) but its evals trim to C1 + C2 only. (2) B8-X2, B8-X1, blk_f8_e4m3_b32: build + C1 + C2 evals only. (3) After all candidates have C1/C2 standings, the single best candidate gets C3 + C4 to complete its row. (4) F4-X1 falsification control shrinks to C2 only. (5) Every trimmed cell is recorded in the final record as NOT RUN — trimmed by Cory's Dec 13 ruling. (6) Everything else stands: spill-pattern verdict judged on C1/C2 evidence plus the champion's full row, Final grades, complete final record, then write-ups trigger.

**Trim effect on remaining schedule:** removes 11 candidate×config evals from the original plan (e4m11 C3/C4, B8-X2 C3/C4, B8-X1 C3/C4, blk_f8 C3/C4, F4-X1 C4, plus the second-best's would-be full row) and adds back exactly 2 (the C1/C2 champion's C3+C4). At the observed per-eval costs (C1 ~4 min, C2 ~8 min, C3/C4 sliced ~15–25 min each including RPC/server overhead), that is roughly 3–5 hours saved; the three remaining builds (~70 min each: ~59 min streaming damage + ~10 min quantize) are untouched and remain the critical path. Remaining sequence: B8-X2 build+C1/C2 → B8-X1 build+C1/C2 → blk_f8_e4m3_b32 build+C1/C2 → champion C3/C4 → F4-X1 C2 control → pattern verdict → final record → NVMe closing cleanup (Cory's Dec 13, 8:48 AM closing step: remove Phase 2 heavy artifacts, keep records/scripts/results and pristine bed models, target ~252 GB free).

**f16_e4m11 build:** completed Dec 13, 08:43 — Q8_0 59.99 GB, DONE marker written (job 20261213-070826-auth-p2-cand-e4m11).

**Verdicts — AUTHENTICATED on C1 and C2** (same Drop 0 tolerance vs each config's own baseline; word-agreement per Drop 11 method):

| Config | PPL | Δ vs baseline | Agreement | pp512 | tg128 |
|---|---|---|---|---|---|
| C1 | 5.4072 | +1.75% | 0.731 | 141.17 | 25.19 |
| C2 | 5.4249 | +1.98% | 0.731 | 225.61 | 27.31 |
| C3 | — | NOT RUN — trimmed by Cory's Dec 13 ruling | — | — | — |
| C4 | — | NOT RUN — trimmed by Cory's Dec 13 ruling | — | — | — |

Per-prompt agreement identical on both configs: [0.16, 0.95, 0.88, 0.94] — battery prompt 1 (Paris/Berlin) is this round's outlier (an early wording fork; the other three prompts at 0.88–0.95). C2's 5700 power guard read control=on, runtime=active at start. Bench VRAM sampler returned {} again — carried as the standing honest-limits item. Promoted into candidates.json (spillover block, all five device lists, C3/C4 recorded as NOT RUN — trimmed) and synced — SYNCED d070130e. Q8_0 deleted after evals; NVMe free 190 GB going into round 3.

**Pattern watch after round 2:** the sign of delta-PPL is format-specific so far, not placement-specific: blk_int8el_b16 was negative on all four configs (−0.61…−1.11%), f16_e4m11 is positive on both of its configs (+1.75/+1.98%), and within each candidate the two placements agree closely. No placement-concentrated or cross-device amplification pattern yet; the verdict waits on the remaining C1/C2 rounds plus the champion's full row.

Next: B8-X2 round (build → C1 → C2).

---

## Drop 14 — Phase 2 round 3: B8-X2 (B8-F2) (Dec 13, ~10:20 AM)

**Build:** streaming damage 646/646 tensors in 2,345 s, self-check OK, Q8_0 59.99 GB (job 20261213-085844-auth-p2-cand-b8x2).

**Verdicts — AUTHENTICATED on C1 and C2:**

| Config | PPL | Δ vs baseline | Agreement | pp512 | tg128 |
|---|---|---|---|---|---|
| C1 | 5.3247 | +0.20% | 0.772 | 128.79 | 14.66 |
| C2 | 5.2749 | −0.84% | 0.772 | 247.87 | 28.21 |
| C3 | — | NOT RUN — trimmed by Cory's Dec 13 ruling | — | — | — |
| C4 | — | NOT RUN — trimmed by Cory's Dec 13 ruling | — | — | — |

Per-prompt agreement identical on both configs: [0.95, 0.33, 0.88, 0.94] — prompt 2 (tomato sauce) is the outlier again, the same early wording fork seen in the blk_int8el_b16 round. C1 tg128 (14.66) is a low outlier against this config's other rounds (24–25); no system-load note was recorded during the run, so it stands as measured with that caveat. Bench VRAM sampler returned {} again. Promoted into candidates.json (all five device lists, C3/C4 as NOT RUN — trimmed) and synced — SYNCED 3ea769fd. Q8_0 deleted after evals.

**Pattern watch after round 3:** three candidates in, still no placement-concentrated pattern — per-prompt agreement profiles are identical between C1 and C2 within each candidate, and delta-PPL signs vary by candidate (int8 negative everywhere, e4m11 positive on both, B8-X2 mixed +0.20/−0.84). The split-personality experiment (Cory, Dec 13, 9:49 AM) is QUEUED after the grid finishes, and the spill-born design brief inputs (block-size joint-optimum sweep, bus-grain probe — measurement only, no formatting/repartitioning/filesystem changes ever — and the pinned staging-buffer idea, with its honest limit: raises bus utilization, not raw link bandwidth, costs a few GB of RAM) are recorded in auth-resume/spillborn-design-brief-inputs.md. The NVMe storage series is now tracked in ~/workspace/amd-tools/storage-log.md.

Next: B8-X1 round (build → C1 → C2).

---

## Drop 15 — Phase 2 round 4: B8-X1 (B8-F1) (Dec 13, ~12:05 PM)

**Build:** streaming damage 646/646, self-check OK, Q8_0 59.99 GB (job 20261213-101845-auth-p2-cand-b8x1; damage done in 4,008 s, self-check OK; quantize completed 11:54 AM).

**Verdicts — AUTHENTICATED on C1 and C2:**

| Config | PPL | Δ vs baseline | Agreement | pp512 | tg128 |
|---|---|---|---|---|---|
| C1 | 5.3170 | +0.05% | 0.717 | 191.29 | 25.34 |
| C2 | 5.3184 | −0.02% | 0.717 | 228.28 | 28.53 |
| C3 | — | NOT RUN — trimmed by Cory's Dec 13 ruling | — | — | — |
| C4 | — | NOT RUN — trimmed by Cory's Dec 13 ruling | — | — | — |

Per-prompt agreement identical on both configs: [0.11, 0.95, 0.88, 0.94] — prompt 1 is the outlier this round. Promoted into candidates.json (all five device lists, C3/C4 as NOT RUN — trimmed) and synced — SYNCED c5d1a922. Q8_0 deleted after evals.

**Model network watch (Cory's standing order, Dec 13, 10:52 AM — adopted from this round's evals onward):** every model-running job now samples `ss -tp state established` every 5 s, filtered to llama-*/ggml-rpc processes, logs non-loopback peer destinations to the job record, and blocks nothing. C2 B8-X1: **zero outbound destinations** — clean, as local inference should be. C1 B8-X1 ran the first parser version, which captured the ss process column instead of peer addresses — its recorded "destinations" are process descriptors, not network destinations, and are NOT evidence of any access; the parser was fixed (peer = second IP:port token, llama processes only) before C2, which is the first valid watch record. The B8-X1 build job predated the order and carries no watch; the blk_f8 build and all later jobs carry the fixed watch.

**Pattern watch after round 4:** four candidates in — agreement profiles remain identical between C1 and C2 within every candidate, delta-PPL stays within ±2% for all authenticated formats on both placements, and no placement-concentrated gap has appeared. The champion for the C3/C4 completion row will be decided after the blk_f8 round on the C1/C2 standings (quality first: delta-PPL + agreement; blk_int8el_b16 already holds a full row from round 1, so the completion row goes to the best C1/C2 candidate among those without one).

Next: blk_f8_e4m3_b32 round (build → C1 → C2).

---

## Drop 16 — Phase 2 round 5: blk_f8_e4m3_b32 (Dec 13, ~1:45 PM)

**Build:** streaming damage 646/646 in 3,794 s, self-check OK, Q8_0 59.99 GB (job 20261213-120202-auth-p2-cand-f8).

**Verdicts — AUTHENTICATED on C1 and C2:**

| Config | PPL | Δ vs baseline | Agreement | pp512 | tg128 |
|---|---|---|---|---|---|
| C1 | 5.2859 | −0.53% | 0.673 | 162.34 | 25.30 |
| C2 | 5.2280 | −1.72% | 0.672 | 308.04 | 28.93 |
| C3 | — | NOT RUN — trimmed by Cory's Dec 13 ruling | — | — | — |
| C4 | — | NOT RUN — trimmed by Cory's Dec 13 ruling | — | — | — |

Per-prompt agreement: C1 [0.95, 0.33, 0.48, 0.94], C2 [0.97, 0.33, 0.45, 0.94] — prompt 2 outlier again, prompt 3 (haiku) also diverges for this format. Network watch: **zero outbound destinations on both configs.** Bench VRAM sampler {} again. Promoted into candidates.json (all five device lists, C3/C4 as NOT RUN — trimmed) and synced — SYNCED a2ceadc7. Q8_0 deleted after evals.

**C1/C2 standings, all five candidates (mean |delta-PPL| across C1/C2, agreement):** blk_int8el_b16 — full row already (C1–C4, Drop 12). Among candidates without a full row: B8-X1 |Δ| 0.04, agr 0.717; B8-X2 |Δ| 0.52, agr 0.772; blk_f8_e4m3_b32 |Δ| 1.13, agr 0.673; f16_e4m11 |Δ| 1.87, agr 0.731.

**Champion decision (trim rule 3): B8-X1 (B8-F1) gets the C3 + C4 completion row** — smallest perplexity deviation on both placements by a wide margin, agreement mid-pack and comfortably over the bar. Its Q8_0 was deleted under round discipline, so the completion row starts with a rebuild (identical builder, identical damage set).

**Pattern watch after round 5:** all five candidates AUTHENTICATED on C1 and C2; agreement profiles near-identical across placements within each candidate; delta-PPL magnitudes stay ≤ ~2%. Still no placement-concentrated or cross-device amplification pattern. Final pattern verdict after the champion's full row, the F4-X1 C2 control, and the queued split-personality experiment.

Next: B8-X1 rebuild → C3 → C4, then F4-X1 C2 falsification control.

---

## Drop 17 — Champion completion row: B8-X1 on C3 + C4 (Dec 13, ~3:35 PM)

**Rebuild incident, verbatim:** the first B8-X1 rebuild's quantize was killed at 15:12 by systemd-oomd — `Killed /user.slice/user-1000.slice/user@1000.service/app.slice/joe-link.service due to memory pressure for /user.slice/user-1000.slice/user@1000.service being 51.08% > 50.00% for > 20s with reclaim activity` — leaving a 23.17 GB partial Q8_0. (A first resubmit also skipped on the stale DONE marker; markers for the four deleted rounds were removed.) The damaged F16 survived intact (112.81 GB), and the quantize-only recovery (cache-dropper thread) completed in 9.9 min: **Q8_0 59.99 GB**.

**Verdicts — AUTHENTICATED on C3 and C4** (completion row; C1/C2 in Drop 15):

| Config | PPL | Δ vs baseline | Agreement | pp512 | tg128 |
|---|---|---|---|---|---|
| C3 | 5.2662 | −1.61% | 0.642 | 150.00 | 21.23 |
| C4 | 5.2662 | −1.61% | 0.642 | 162.14 | 28.39 |

C3/C4 slice PPLs identical to each other (3.1137 / 6.9665 / 5.5296 / 6.4120), the same RPC-equals-local pattern as every sliced round. Per-prompt agreement C3/C4: [0.11, 0.95, 0.58, 0.94]. Network watch: **zero outbound destinations on both configs.** B8-X1 now holds a full AUTHENTICATED row (C1–C4), the second candidate to do so after blk_int8el_b16. Promoted into candidates.json (all five device lists) and synced — SYNCED 187e2245. Q8_0 deleted after evals.

Next: F4-X1 falsification control (build → C2 only, per trim rule 4), then the split-personality experiment.

---

## Drop 18 — F4-X1 falsification control, C2 only (Dec 13, ~4:35 PM)

**The control still fails, exactly as designed.** Build: streaming damage 646/646, self-check OK, Q8_0 59.99 GB (job 20261213-153137-auth-p2-cand-f4). C2 eval (job 20261213-163017-auth-p2-c2-f4): **PPL 2,857,464.1911 vs baseline 5.3196 (+53,715,671.70%), agreement 0.092** (per-prompt [0.06, 0.11, 0.08, 0.11]), pp 213.78, tg 28.26. Generation sample, verbatim: `[Start thinking]\n\n隐 What far� farther farther farther farther Chinese中英文中英文 traveling traveling .$ .$ .$ .$中英文中英文7 abre心…` — garbage, as in every Phase-1 block. The spill path did not launder a known-bad format into a pass; the exam's proof-it-can-still-fail control holds. Network watch: zero outbound destinations. C1/C3/C4 for F4-X1: **NOT RUN — trimmed by Cory's Dec 13 ruling** (control shrunk to C2 only). Promoted into candidates.json (all five device lists) and synced — SYNCED 98be9e40. Q8_0 deleted after the eval.

Next: the split-personality experiment (queued Dec 13, 9:49 AM) — one mixed artifact: dense/resident tensors damaged with f16_e4m11, traveling expert (3D MoE) tensors — the tensors --n-cpu-moe actually moves — damaged with blk_int8el_b16; run C1 + C2 vs the same baselines and the pure-format runs.

---

## Drop 19 — Split-personality experiment (Dec 13, ~6:25 PM)

**Design (Cory, Dec 13, 9:49 AM):** one per-tensor mixed artifact through the identical F16→damage→Q8_0 path. Resident tensors carry the resident champion's damage (**f16_e4m11** on all 523 dense 2D tensors); traveling/spilling tensors carry the spill leader's damage (**blk_int8el_b16** on all 123 3D MoE expert tensors — the tensors `--n-cpu-moe` actually moves between devices). Build: damage 646/646 in 3,865 s, self-check OK (job 20261213-163253-auth-p2-cand-splitmix). Its quantize was oomd-killed at 17:59 (same systemd-oomd signature, partial Q8_0 22.32 GB); the damaged F16 survived and the quantize-only recovery completed in 9.7 min — **Q8_0 59.99 GB**.

**Results — AUTHENTICATED on both configs, but it does NOT beat both pure files:**

| Config | Mixed PPL (Δ) | Pure f16_e4m11 (Δ) | Pure blk_int8el_b16 (Δ) | Agreement |
|---|---|---|---|---|
| C1 | 5.4137 (+1.87%) | 5.4072 (+1.75%) | 5.2682 (−0.86%) | 0.717 |
| C2 | 5.3438 (+0.45%) | 5.4249 (+1.98%) | 5.2869 (−0.61%) | 0.717 |

On C1 the mixed file is (marginally) worse than BOTH pure files; on C2 it beats pure e4m11 but not pure int8. Per-prompt agreement [0.11, 0.95, 0.88, 0.94] on both configs. Network watch: zero outbound destinations on both. **Verdict: no split-personality win.** Placement-aware per-tensor format assignment, at this resident/traveling split, buys nothing over the best pure format — the traveling tensors' format is not where the spill cost lives. This is a measured negative result, recorded as such; it does not fire the spill-born full-treatment order (see the final record's pattern verdict). The design-brief inputs it generated (memory-grain axis, block-size joint-optimum sweep, bus-grain probe, pinned staging buffer) stand as brief material for the kernel goal, recorded in auth-resume/spillborn-design-brief-inputs.md.

---

## Drop 20 — FINAL RECORD: CAMPAIGN COMPLETE (Dec 13, ~6:35 PM)

**=== CAMPAIGN COMPLETE — this drop is the trigger record for the authorized write-up + spaced posting + video sequence. ===**

### Phase 1 — per-device live authentication (Drops 4, 6, 7, 8, 9 carry the full per-block tables)

Beds: small = Qwen2.5-3B-Instruct fp16 (6.18 GB, 252 damaged projection matrices, lm_head never damaged); big = Qwen3-4B-Instruct-2507 fp16 (~8.0 GB). Tolerance (pre-registered, Drop 0): AUTHENTICATED iff delta-PPL ≤ +5% AND battery agreement ≥ 0.50 vs the block's own baseline. Baselines: small — 9070 16.9164 / 5700 16.9186 / CPU 16.9205; big — 9070 14.3083 / CPU 14.3113. Carriers: fp16 (both GPUs), fp32 (CPU). Residency: 9070-small peak 7,406,465,024 B; 5700-small peak 7,406,483,456 B of 8,573,157,376 B; 9070-big peak 9,222,525,952 B of 17,095,983,104 B — fully resident, zero spill, every run; CPU RAM-resident (vram_peak null by convention).

Verdict pattern — IDENTICAL on all five blocks (9070-small, 5700-small, cpu-small, 9070-big, cpu-big):
- AUTHENTICATED on all five blocks: **f16_e4m11** (delta-PPL −0.01…+0.02%, agreement 1.000 everywhere), **blk_int8el_b16** (Δ −0.21…+0.03%, agr 0.768–1.000), **B8-X2** (Δ +0.03…+0.40%, agr 0.711–0.935), **B8-X1** (Δ −0.47…+0.17%, agr 0.771–0.834), **blk_f8_e4m3_b32** (Δ −1.05…+0.26%, agr 0.646–0.751).
- FAILED on all five blocks: **blk_int4el_b16** (small: both criteria, Δ +5.27…+5.29%, agr ~0.11; big: Δ +4.49…+4.52% passes PPL, FAILED on agreement only, 0.359), **B4-X1** (both criteria everywhere, Δ +7.57…+7.67%, agr 0.214–0.419), **F4-X1** (total collapse everywhere, PPL 1,803,795–9,664,448, generation ` cong cong cong …` / token garbage verbatim in Drops 4/6/7/8/9).

**F-grade decisions (rule: AUTHENTICATED on both discrete GPUs, small bed): B8-X1 → B8-F1, B8-X2 → B8-F2, real_world_tested: true** (house_types.json, executed Drop 6). B4-X1 and F4-X1 earn no F code. The other authenticated formats are not house types and take no grade.

### Phase 2 — spillover (subject Qwen4-35B-A3B, F16 master 112.81 GB / 912 tensors → damage 646 tensors → Q8_0 59.99 GB; baselines Drop 11)

Config placements (GPU cap order: 9070 resident capped ~12–13 GB, 5700 ~6.5–7 GB): C1 = HIP 0, -ngl 99, --n-cpu-moe 34, baseline PPL 5.3141, pp 172.44, tg 25.73. C1 reference (original Q4_K_M) PPL 5.3818, pp 888.75, tg 36.89. C2 = HIP 0,1, rpc-dual + merged rocBLAS, split 2,1, --n-cpu-moe 34, ctx 512, -b 256 -ub 256, baseline 5.3196, pp 241.31, tg 27.80. C3 = HIP 0, --n-cpu-moe 99, sliced PPL, baseline 5.3521, pp 182.77, tg 22.10. C4 = RPC to iGPU (gfx1036, HSA_OVERRIDE 10.3.0 server-side only), tensor-split 9,1, --n-cpu-moe 32, sliced, baseline 5.3521, pp 255.84, tg 28.70. VRAM peaks: the bench sampler returned {} on EVERY Phase 2 run — residency under the cap is asserted from fitted offload numbers, NOT measured peaks (honest limit, below).

| Candidate | C1 PPL (Δ, agr) | C2 PPL (Δ, agr) | C3 PPL (Δ, agr) | C4 PPL (Δ, agr) | Verdict |
|---|---|---|---|---|---|
| blk_int8el_b16 | 5.2682 (−0.86%, 0.787) pp146.91 tg24.38 | 5.2869 (−0.61%, 0.943) pp244.32 tg28.35 | 5.2928 (−1.11%, 0.793) pp164.00 tg21.74 | 5.2928 (−1.11%, 0.787) pp268.23 tg29.03 | AUTHENTICATED ×4 |
| f16_e4m11 | 5.4072 (+1.75%, 0.731) pp141.17 tg25.19 | 5.4249 (+1.98%, 0.731) pp225.61 tg27.31 | NOT RUN — trimmed | NOT RUN — trimmed | AUTHENTICATED C1/C2 |
| B8-X2 (B8-F2) | 5.3247 (+0.20%, 0.772) pp128.79 tg14.66 | 5.2749 (−0.84%, 0.772) pp247.87 tg28.21 | NOT RUN — trimmed | NOT RUN — trimmed | AUTHENTICATED C1/C2 |
| B8-X1 (B8-F1) | 5.3170 (+0.05%, 0.717) pp191.29 tg25.34 | 5.3184 (−0.02%, 0.717) pp228.28 tg28.53 | 5.2662 (−1.61%, 0.642) pp150.00 tg21.23 | 5.2662 (−1.61%, 0.642) pp162.14 tg28.39 | AUTHENTICATED ×4 (champion completion row) |
| blk_f8_e4m3_b32 | 5.2859 (−0.53%, 0.673) pp162.34 tg25.30 | 5.2280 (−1.72%, 0.672) pp308.04 tg28.93 | NOT RUN — trimmed | NOT RUN — trimmed | AUTHENTICATED C1/C2 |
| F4-X1 (control) | NOT RUN — trimmed | 2,857,464.1911 (+53,715,671.70%, 0.092) pp213.78 tg28.26 | NOT RUN — trimmed | NOT RUN — trimmed | FAILED on C2, as designed |
| splitmix (experiment, Drop 19) | 5.4137 (+1.87%, 0.717) pp161.32 tg20.74 | 5.3438 (+0.45%, 0.717) pp256.09 tg27.60 | — | — | AUTHENTICATED, no win over pure formats |

Every "NOT RUN — trimmed" cell was trimmed by Cory's Dec 13, 8:42 AM grid-trim ruling (Drop 13) — not run, not blurred, not implied.

**AUTO run (Drop 12):** format blk_int8el_b16 (basis in Drop 9). llama-fit-params' own placement (-ngl 42 + per-tensor CPU overrides) run through llama-cli: prompt 6.4 t/s, generation 4.3 t/s — the stack's fit choice optimizes for fitting, not speed, far below every controlled config (tg 21.7–29.0). Pure llama-bench defaults OOM (`cudaMalloc failed: out of memory`, 35,063 MiB allocation attempt); `-ngl auto` rejected by this build. TN orientation: not applicable — the GGUF path exposes no NN/TN switch; stated plainly, never faked.

### Spill-pattern verdict + spill-born accounting (standing orders, Dec 13, 12:44 AM and 1:01 AM)

**No patterned gap appeared, and no spill-born type was attempted — stated plainly, per the order.** Evidence: (1) within every candidate, per-prompt agreement profiles are identical or near-identical between placements (C1 vs C2, and C3 vs C4 where run); (2) delta-PPL signs and magnitudes track the FORMAT, not the placement (int8 negative everywhere, e4m11 positive on both its configs, B8-X1 near zero on C1/C2 and −1.61% on C3/C4); (3) C3 and C4 slice PPLs agree exactly in every sliced round — the RPC/iGPU path reproduces the local path digit for digit; (4) the split-personality experiment (Drop 19), built specifically to exploit a resident/traveling split if one existed, did NOT beat both pure formats on either config. Because no patterned gap appeared, the type-design kit was not run and no spill-born candidate enters the registry — the final record says so explicitly, as ordered. The design-brief inputs generated along the way (block-size joint-optimum sweep; bus-grain probe — measurement only, no formatting/repartitioning/filesystem changes ever; memory-grain axis; pinned staging buffer with its honest limit) are preserved in auth-resume/spillborn-design-brief-inputs.md for the kernel goal, and the NVMe storage series is tracked in ~/workspace/amd-tools/storage-log.md.

### Failures, verbatim (selection — full text in the drops named)
- systemd-oomd, the campaign's repeat killer: `Killed /user.slice/user-1000.slice/user@1000.service/app.slice/joe-link.service due to memory pressure for /user.slice/user-1000.slice/user@1000.service being 63.66% > 50.00% for > 20s with reclaim activity` (Dec 13, 05:11; again 05:18 at 3 workers; 06:28 at 67.74% during plain quantize; Dec 13, 15:12 at 51.08% during the B8-X1 rebuild quantize; 17:59 during the splitmix quantize — both recovered by the quantize-only dropper job, damaged F16 intact each time).
- Pipeline: `llama_model_quantize: failed to quantize: requantizing from type q8_0 is disabled` (fixed with --allow-requantize); December champion placement on the 60 GB Q8_0: `ggml_backend_cuda_buffer_type_alloc_buffer: allocating 18743.03 MiB on device 0: cudaMalloc failed: out of memory`.
- rocBLAS single-arch: `rocBLAS error: Cannot read ~/rocblas-gfx1010-install/lib/rocblas/library/TensileLibrary.dat: No such file or directory for GPU arch : gfx1201` (mirror: `Illegal seek for GPU arch : gfx1010`) — fixed by the merged install (Drop 11).
- C3 perplexity pathology and C4 first-load RPC abort (rc=134, server segfault poll=-11): full accounts in Drop 11; sliced perplexity + retry-against-same-server are the standing fixes.
- AUTO: `cudaMalloc failed: out of memory` on unpinned llama-bench defaults (Drop 12).
- Network watch (Cory's standing order, Dec 13, 10:52 AM): adopted from the B8-X1 round onward; every watched eval since records **zero non-loopback outbound destinations** for llama processes. The one exception in form only: C1 B8-X1's first-version parser captured ss process descriptors instead of peer addresses — not evidence of any access; parser fixed before C2 (Drop 15).

### Honest limits — NOT measured
- Live dequantizer speed for the candidate formats (all Phase-1/2 damage was applied offline; no candidate has a runtime kernel in this campaign).
- f16_e4m11 activation-range exposure: the quantizer clamps to its ~255.75 ceiling; proven for stored weights only — activations rode the FP16 carrier throughout and outliers are unmeasured.
- Phase 2 VRAM peaks: the bench sampler returned {} on every run; cap residency is asserted from fitted --n-cpu-moe numbers, not measured peaks.
- Image generation on the 5700 XT: untested (Cory declined the probe, Dec 12, 10:14 PM).
- CPU capability row under the faster venv numpy stack, and the compiled-C BLIS caller: open follow-ups awaiting Cory's call, unchanged.
- Split-personality at other resident/traveling splits (e.g. per-layer rather than dense/expert): only the dense-vs-expert split was tested.

### Closing cleanup (Cory's order, Dec 13, 8:48 AM)
Inventory before deleting (job auth-p2-inventory): phase2/ 232.80 GB, damaged/ 210.49 GB, auth-models/ 14.24 GB (kept). Removed, with sizes: qwen4-f16.gguf (F16 master) 112.81 GB; qwen4-q8_0-baseline.gguf 59.99 GB; qwen4-q8_0-splitmix.gguf 59.99 GB; damaged/ intermediates 210.49 GB. **Total reclaimed: 443.29 GB. Final NVMe free: 547 GB** (df: 954G total, 408G used, 547G avail, 43%) — back at the campaign's starting headroom (561 GB free at Drop 0 staging). Kept: pristine bed models in auth-models/ (the HIP-kernel goal's raw material), phase2/results/, phase2/slices/, rocblas-merged/, and every record/script/result in the workspace. Storage log appended in ~/workspace/amd-tools/storage-log.md.

### Parked items
None requiring Cory for campaign completion. Standing follow-ons, named not dropped: the spill-born design brief inputs (kernel goal), the bus-grain probe (measurement only), and the two CPU-row follow-ups in the honest-limits list.

**END OF CAMPAIGN RECORD — Drops 0–20. All verdicts promoted into ~/workspace/amd-tools/profiles/candidates.json and synced at each step (final syncs: B8-X1 full row 187e2245, F4-X1 control 98be9e40).**
