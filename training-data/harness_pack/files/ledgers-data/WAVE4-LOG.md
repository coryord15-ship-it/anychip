# AnyChip wave 4 — master log (parked-queue run)

Cory's order, Dec 31, 2026 (~1:22 PM ET): "Run the parked ones." All 32 PARKED items from ~/workspace/anychip-inventions/QUEUE.md: #2–#5, #8–#21, #24–#32, #46–#50. Rules: PC GPU work serialized (one test at a time); nothing posts anywhere (files only); gfx1010 material board-only, never GitHub; model loads bounded with verified unload; no reboot / no Windows boot (#49 LM Studio leg = blocked-on-Windows by design); honest verdicts, dead claims recorded dead.

Environment (recon jobs 20261231-132424 / -132452 / -132520 / -132610, Dec 31, 2026): PC booted to Linux (kernel 7.0.0-56), Joe Link agent 1.4-linux idle. D: drive = /mnt/nvme-stage (rw), C: = /mnt/win-c (ro). Stacks: stock ROCm 7.2.4, install-base2, install-pr2 in ~/rocm-pr16616-nt-validation-20261230/. torch 2.11.0+rocm7.2 venv at ~/torch211-venv. Vulkan tools present. sudo passwordless. All on-disk llama.cpp trees are Windows builds (.exe) — a Linux HIP llama.cpp is being built in wave 4 for the serving items. Key assets: Glimmer HF safetensors at /mnt/nvme-stage/models/glimmer-1.5-hf; trellis codebooks at /mnt/nvme-stage/our-exl3/codebook/; Glimmer door files (master F16 GGUF, Q4_K_M baseline, Q8 shadow container, per-shard manifests + parts/) at /mnt/nvme-stage/our-exl3/doors/glimmer/ — so #29's retrospective shard grade is feasible (shards NOT gone); Qwen4 UD-Q4_K_M GGUF at /mnt/nvme-stage/models/llm/unsloth/Qwen4-35B-A3B-GGUF/; Glimmer Q3_K_M at /mnt/nvme-stage/models/llm/meta-models/Muse-Glimmer-1.5-30B-GGUF/.

Joe-side items fanned out to VM workers: #9/#11/#31 (data-fitting), #15/#50 (game-data grading + postability gate doc). #25 (quant-file census) is header-only python — it runs on the PC because that is where the files live; zero GPU use, noted here as the one deviation from its "Joe-side" label.

## STANDING RULE — 5700 XT emulated paths only (Cory, Dec 31, 2026, effective immediately, mid-wave)

Any test or measurement on the RX 5700 XT (gfx1010) must run through OUR emulated paths — the BF16 shim, INT4/FP8 emulation, the INT8 weight path, our published rocBLAS, and the minimal hipBLASLt seed install — never the stock system ROCm routes, with the fix state verified first (already required). Any write-up of a 5700 result (board entries included) must carry a link to the emulated-path work: https://github.com/coryord15-ship-it/rx5700xt-rocm. 5700 material stays board-only, never GitHub.

### Wave-4 items flagged under this rule (measured the 5700 through stock routes BEFORE the rule landed — NEED RERUN under the rule)

- **#28 (peak-bandwidth sweep), 5700 leg** — G2b job 20261231-141948: copy 400.1 GB/s / write 434.2 GB/s on the 5700 XT came from a plain HIP kernel compiled with stock hipcc against the stock runtime. Not one of the emulated paths. Numbers are quarantined: do not quote them as 5700 results until rerun under the rule.
- **#14 (allocation-ceiling census), 5700 leg** — G2 job 20261231-141854 + G2b: largest single hipMalloc on the 5700 (7.75 GiB of 7.98 GiB reported) was measured through the stock HIP runtime (ctypes libamdhip64). Runtime allocation is not a BLAS route, but the rule says any test/measurement, so this leg is flagged for rerun/confirmation under the rule too.
- **#2 (lies census), 5700 leg** — the 5700 claim-vs-measured comparison inherits the #28/#14 stock-route numbers above; flagged with them.
- G2's torch part also *attempted* the 5700 and segfaulted (−11, the known torch-2.11-on-gfx1010 failure) — no measurement was produced, so nothing to rerun there; recorded for completeness.
- NOT flagged: all G1/G1b/G1c/G3 GEMM work (9070 XT only); #27 sentinel (9070 only); recon inventory reads (rocminfo/lspci — not measurements). Wave-3's #43 census is not a wave-4 item and is out of this flag's scope.
- Going forward in wave 4: #16 (Lock Audit) and any other item touching the 5700 will either run its 5700 legs through the emulated paths above or record those legs as not-run under this rule. The 5700 fix set was applied and recorded in G2 (power/control=on) before those runs, per the pre-existing requirement.

## Chronology (Dec 31, 2026, ET)

- 1:24–1:26 PM — Recon jobs 1–4: environment above established. No llama.cpp Linux binaries exist on the box.
- ~1:28–1:30 PM — llama.cpp HIP build job (20261231-132758): fresh Linux build at ~/wave4-llama/ (commit 6ea86e8 as reported by the binary), exit 0. Enables the serving items.
- 1:32 PM — G1 job (20261231-133244, 98.4 s): hipBLASLt core batch (#17, #18, #46, #48 partial, #3 partial, #27, #2 partial). Raw on PC: ~/wave4-results-g1/.
- 1:37 PM — G1b job started; CANCELLED by the coordinator at ~2400 s driver timeout (POST /cancel): the cmpr leg hung on FP16 TN 16×2×1048576 with random inputs (the #44 hang species, now in TN too). Partial results (34 rows) were incrementally saved and fetched — all 7 remaining workspace-flip comparisons completed, all bit-identical. See Incidents.
- 2:18 PM — G1c job (20261231-141820): batch-pick remainder + determinism rerun, all clean.
- 2:18 PM — G2 job (20261231-141854): #28/#14/#20/#10/#2 device batch. Torch part segfaulted on the 5700 XT (−11, known failure) after the 9070 leg; p14 read a bogus 1.75 GiB ceiling on all devices (ctypes bug, see Incidents).
- 2:19 PM — G2b job (20261231-141948): p14 fixed (9070 15.75 GiB / 5700 7.75 GiB / iGPU 15.0 GiB), p20 launch census, amd-smi claims. HIP bandwidth probe produced no rows in-job; rerun standalone (job 20261231-142050) gave 9070 copy 561.7 / 5700 copy 400.1 / iGPU copy 67.9 GB/s.
- ~2:21 PM — Cory's emulated-paths rule for the 5700 XT landed (see the rule section above); the #28/#14/#2 5700 legs were flagged for rerun at that point.
- 2:21 PM — G3 job (20261231-142117) FAILED at compile (hipblasLtEpilogue_t type name); fixed and compile-checked (20261231-142146), rerun as G3b (20261231-142211): #19 epilogue + #4 activation + #5 block-sparse + #8 ladder. FP8 _scaled_mm legs failed on a layout contract; int8 erronly rows later found to skip rounding (see Incidents).
- 2:24 PM — G3b-remedial (20261231-142432): _int_mm verified exact; FP8 both-operands error measured (timings invalid — quantization inside the timed call, disclosed); BSR confirmed unimplemented on ROCm.
- 2:25 PM — G3c (20261231-142519): FP8 pre-quantized timings (202–251 TF square; 100–104 TF at long-K, below bf16).
- 2:25–2:27 PM — Tensor recon (trecon/trecon2): doors_lib API, manifest locations, sensitivity map structure established.
- 2:27 PM — T job (20261231-142733): #25 census + #29 shard grade + #12 Glimmer half completed; died at the Qwen4 sampling leg (doors_lib.q8_0_roundtrip_rel_l2 imports tq_ref, not importable from that path). Q3_K_M path also corrected in the follow-up (real filename: Particle-…-Q3_K_M.gguf).
- 2:28 PM — T2 (20261231-142835): #25 completed (Q3_K_M census, 0 missing/extra), #12 completed (Qwen4 ρ≈0.77).
- 2:29–2:32 PM — T3/T4/T6 recon chain for #26: located tq_ref + step1b_lib + the true shared book file (codebook_trellis_shared_had.npy). T5/T7: control encodes reproduced home numbers (0.15056/0.15049). T8 (20261231-143210): #26 transfer encodes (Qwen4 0.15038–0.15084 — portable). T9 (20261231-143244): #13 cross-corpus persistence (mean Spearman 0.317).
- 2:33 PM — S1 (20261231-143330): every llama-bench run segfaulted (rc 139) after 3-GPU enumeration — the recorded 3-GPU segfault; fixed by ROCR_VISIBLE_DEVICES=0 in S1b (the ledger's own workaround).
- 2:34–2:44 PM — S1b (20261231-143418): ROCR fix worked; all benches rc=0 through p21_q4_0_p16384. KV meta: 52 layers, 2 KV heads, head_dim 128, sliding window 2048.
- **2:45 PM — COORDINATOR ERROR (disclosed):** the coordinator misread S1's segfault tail as S1b's state, concluded the agent was wedged when /ping showed current_job=S1b (it was legitimately still running its last legs), and POSTed /cancel — killing S1b at 649 s during the p32768 legs. Lost: p21 f16/q8_0 at p32768 + the closing VRAM check. Everything through p21_q4_0_p16384 was already saved in ~/wave4-results-s1b/results.jsonl. The two lost legs were rerun as S1c. A failed submit means the agent is busy — the standing record said so and the coordinator acted against it.
- 2:45–2:51 PM — S1c (20261231-144528): the two cancelled legs rerun clean (p32768 f16 tg 38.01, q8_0 tg 36.92); VRAM after = baseline exactly.
- 2:51 PM — S2 (20261231-145143): #30 complete (1/2/4 sessions). #47 failed on data size (calib text = 1589 tokens < the 2048 minimum at -c 1024); #32 failed on source ID (the gap-probe "GGUF" is not a GGUF — see S2c).
- 2:52 PM — S2b: #47 aggregates landed (Q4 2.200 vs Q3 3.525 whole-file) but per-chunk lines weren't emitted (n=1); #32 stopped on mmproj tensor naming.
- 2:54 PM — S2c: #47 distribution complete (8 segments × 256 tok). #32 stopped on the T30 type-id gap in doors_lib's table (same unnamed type as #25 found in Qwen4).
- 2:55 PM — S2d: #32 variants built; llama-cli flag error (-no-cnv invalid in this build) voided the load attempts.
- 2:56 PM — S2e: #32 loader census complete for bad-dtype / truncated / error-text legs (all hard errors); the mmproj missing-tensor leg couldn't reach the tensor stage (CLIP check fires first) — superseded by S2f's real-LM leg.
- 2:56–3:03 PM — S2f (20261231-145644): real-LM missing-tensor leg — hard error in 1.6 s ("tensor 'blk.0.ffn_down.weight' not found"); control generated normally. The coordinator's driver process was SIGTERM'd mid-job by a runtime turn boundary; the job ran to completion agent-side and its results were read back from /status. No data lost.
- 3:03–3:04 PM — G4 (20261231-150352) + G4b/G4c source greps: #16 inventory + fix-state verification; #49 workspace constant found (common-context.cuh:263-272).
- **Wave 4 complete ~3:05 PM ET.** All 32 items have verdicts in QUEUE.md and results files in ~/workspace/anychip-probes/. Nothing was posted anywhere.

## Per-item verdicts

- **#2 Lies census — RAN.** FP32 GEMM 63% of spec peak; BF16/FP16 ~40% of dense matrix spec; amd-smi CU=64 vs torch CU=32 (WGP) disagreement; driver max GFX clock 2570 MHz vs 2970 marketed. 5700 leg quarantined under the emulated-paths rule. → wave4-2-results.md
- **#3 Determinism grading — RAN / CLEAN.** 200-run in-process, concurrent streams, cross-process, cross-build: no diffs (dyadic scope; FP32 random-input boundary is #48's). → wave4-3-results.md
- **#4 Activation-side grading — RAN / FINDING.** FP8 error is mantissa-set, scale-scope-independent (≈0.026 e4m3); int8 per-row wrecks under channel outliers (0.015 → 0.061); fp16 king (0.00036). → wave4-4-results.md
- **#5 Block-sparse — RAN / DEAD.** No working library path on torch ROCm (BSR mm unimplemented); emulation 13–89× slower than dense. → wave4-5-results.md
- **#8 Lane-divergence grade — RAN / FINDING.** int8 ranks 1st on the Vulkan lane, last on the ROCm lane; fp8 inverts the other way; fp8 also drops below bf16 at long-K within the ROCm lane. → wave4-8-results.md
- **#9 Break-even solver — RAN / CLEAN** (VM worker). Reproduces every recorded hand crossover; two families honestly have none. → wave4-9-results.md
- **#10 Warmth — RAN / FINDING.** Cold first GEMM 34× warm; cold 2 GiB read 1/19 warm speed. → wave4-10-results.md
- **#11 Distribution fingerprint — RAN** (VM worker). → wave4-11-results.md
- **#12 Glimmer transfer grade — RAN.** Fragility ranking transfers at ρ≈0.77; k/v/output tail shared; absolute levels don't transfer. → wave4-12-results.md
- **#13 Heat half-life — PARTIAL BY DESIGN.** No time-resolved router data exists; cross-corpus substitute measured: per-expert heat persistence mean Spearman 0.317 (workload-specific), layer concentration persists (≤0.86). → wave4-13-results.md
- **#14 Allocation-ceiling census — RAN.** No hidden wall: largest single alloc 97–99% of reported on all devices. 5700 leg flagged under the emulated-paths rule. → wave4-14-results.md
- **#15 Ungraded game data — RAN** (VM worker). Floors per data class; SDF split verdict. → wave4-15-results.md
- **#16 Lock Audit — RAN.** Locks sorted into missing vendor support (gfx1010 BLAS absent stock; emulated paths present on box: seed install + published rocBLAS), pick defects (9070; patched tables on box), enumeration fragility (3-GPU segfault → ROCR_VISIBLE_DEVICES=0). Fix state verified on all 10 AMD PCI functions. 5700 ceilings locked pending emulated-path rerun. → wave4-16-results.md
- **#17 Tile-boundary cliffs — RAN / CLEAN NEGATIVE.** No cliff at any swept edge; ratios 1.00–1.15 throughout. → wave4-17-results.md
- **#18 Transpose/LD grade — RAN / FINDING.** Orientation worth up to 2.85× on mid shapes; padded LD a non-event. → wave4-18-results.md
- **#19 Fused-epilogue grade — RAN.** 2.5–2.9× at 512³, ~1.0× at 4096³; fused ≈1 ULP more accurate; pick unchanged by epilogue requests. → wave4-19-results.md
- **#20 Launch-overhead census — RAN.** Queued GEMM launch 7–9.3 µs CPU; sync-per-op 22–32 µs; queue doesn't throttle at 100k depth. → wave4-20-results.md
- **#21 KV-cache ablation — RAN.** Glimmer (2 KV heads): q8_0 −47% KV bytes / q4_0 −72%, flat ~3% decode tax, zero prefill cost at 16k and 32k. Memory tool, not a speed tool. → wave4-21-results.md
- **#24 Attention-path grading — RAN.** FA on HIP llama.cpp: +47% pp4096, +74% pp16384, +2.3–2.5% decode. Prefill feature. Vulkan leg not run. → wave4-24-results.md
- **#25 Quant-file completeness census — RAN / CLEAN.** All Glimmer derived files tensor-complete vs master; Qwen4 type-id-30 tensors noted. → wave4-25-results.md
- **#26 Codebook portability — RAN / FINDING.** Shared book encodes Qwen4 at 0.15038–0.15084 vs Glimmer home 0.15049–0.15056 — fully portable; the 0.1506 plateau is the recipe's floor, not model mismatch. → wave4-26-results.md
- **#27 Picker-boundary sentinel — RAN / ZERO DRIFT.** 176/176 identical on all 3 stacks vs wave 3. → wave4-27-results.md
- **#28 Peak-bandwidth sweep — RAN.** 9070: write 98.5% / copy 87.9% of theoretical; gather 9.6 GB/s. 5700 legs quarantined under the emulated-paths rule. → wave4-28-results.md
- **#29 Shard gate (retrospective) — RAN.** 0/12 shards flaggable; worst 1.0003× median; manifests spot-verified honest. → wave4-29-results.md
- **#30 Concurrent-session grading — RAN.** Aggregate 33.6 → 63.1 → 104.3 t/s at 1/2/4 sessions; per-session −6%/−18%. VRAM baseline verified after each server. 8-session leg not run. → wave4-30-results.md
- **#31 Learned picker — RAN** (VM worker). → wave4-31-results.md
- **#32 Silent-fallback census — RAN / CLEAN.** Zero silent fallbacks: removed tensor, unknown dtype 99, 60% truncation, and a 29-byte error-text file all hard-error with the tensor/reason named. → wave4-32-results.md
- **#46 Neighbourhood picker — RAN / FINDING.** Top-5 rank window recovers best on 44/47; index window dead (distances −20…+24). → wave4-46-results.md
- **#47 Loss-tail grading — RAN.** Q3_K_M vs Q4_K_M loss is broad, not a tail: segment mean ratio 1.58×, worst segment 1.41×, median 1.75×. Recipe shadow unrunnable (no packed reader) — disclosed in the file. → wave4-47-results.md
- **#48 Pick-change determinism — RAN / SPLIT.** Dyadic + BF16: bit-silent. FP32 random inputs: 4009/4096 elements differ in low-order bits, both picks FP64-clean. → wave4-48-results.md
- **#49 Workspace audit — SPLIT.** llama.cpp: fixed internal hipBLAS workspace (4/32 MiB by branch), set once per stream, not configurable; #37 flip family unreachable from serving config, serving shapes don't intersect it. LM Studio leg blocked-on-Windows-boot by design. → wave4-49-results.md
- **#50 Postability gate — DONE** (VM worker). POSTABILITY-GATE.md written into the queue's workflow docs. → wave4-50-results.md

## Incidents / failures

- **G1 cmp pipe desync:** the driver's ask() read only 1 of cmp mode's 3 output lines, desyncing phase tags for the rest of that Bench session. Recovery: mode-keyed re-analysis (job_g1_analyze2.py) recovered every genuine line by its self-describing mode/shape fields; phases run in fresh Bench sessions (p3hash, p27, p2peak) were unaffected. All G1-derived results files note the raw source.
- **G1b cancellation + the #44 hang in TN:** the cmpr leg on FP16 TN 16×2×1048576 with randomized inputs hung >2400 s (driver timeout; job cancelled via POST /cancel). This extends the #44 FP16 long-K random-input hang species from NT to TN. Partial results were saved incrementally and used. No other job was affected; the agent answered /ping immediately after the cancel.
- **G2 p14 ctypes bug:** the first allocation census passed Python ints to hipMalloc without c_size_t argtypes; sizes ≥2 GiB truncated to signed 32-bit and failed, producing a bogus 1.75 GiB ceiling on all three devices. Fixed in G2b; the G2 p14 rows are void and superseded.
- **G2 torch segfault on the 5700:** the torch leg died with −11 when it reached gfx1010 (the known torch-2.11-on-5700 failure, cf. wave-3 #43). No 5700 torch numbers exist from wave 4; the HIP-probe numbers that replaced them are quarantined under the emulated-paths rule (see rule section).
- **G2b HIP probe no-show:** the bandwidth probe compiled and ran but its rows weren't captured in-job (output plumbing); rerun standalone produced the numbers. Cosmetic; data unaffected.
- **G3 first compile failure:** hipblasltEpilogue_t vs the correct hipblasLtEpilogue_t — one-character-class fix, compile-checked before resubmission.
- **G3 FP8 legs:** _scaled_mm initially failed on the row/column-major contract (fixed in G3b by passing the weight as a column-major view); G3b's first FP8 timings included in-call quantization and are invalid as GEMM timings (error rows valid); G3c re-measured with pre-quantized operands.
- **G3 int8 erronly understatement:** the dequantize-first "erronly" path for int8 skipped the rounding step, understating int8 error (0.0087 vs true 0.0157 at M=32 gauss). The _int_mm path was verified exact (G3b probe, max diff 0.0); wave4-4-results.md uses the true-path rows and discloses this.
- **T job tq_ref import:** doors_lib.q8_0_roundtrip_rel_l2 imports tq_ref, which lives in step1b/ and wasn't on the path from the doors dir; #12's Qwen4 leg was rerun in T2 with a local Q8 roundtrip built on doors_lib.q8_0_bytes (verified equivalent construction). No data lost.
- **S1 llama-bench segfaults:** all 10 runs rc 139 immediately after ggml-hip enumerated 3 GPUs — the recorded multi-GPU segfault pattern (cf. the 9070 fixes ledger: ROCR_VISIBLE_DEVICES=0). S1b applies the ledger workaround. The crashed runs left elevated VRAM readings on GPU0/GPU1 in the post-check; S1b re-baselines after a pkill sweep.

## Wave 4 follow-through (Dec 31, 2026, Cory's order ~3:14 PM ET)

The three quarantined 5700 XT legs (#28, #14, and the #2 section built on them) were rerun through the emulated paths, and the quarantine is lifted. This section supersedes the "flagged" status in the rule section above for those three legs; the stock-route numbers stay in the record as SUPERSEDED, never deleted.

### Chronology + jobs
- 3:17 PM — Recon job **20261231-151745-wave4-rerun5700-recon**: agent idle, Linux boot; seed install layout confirmed (~/hipblaslt-gfx1010-install/lib/libhipblaslt.so, Tensile library at lib/hipblaslt/library/gfx1010); stage5 published rocBLAS library confirmed (~/stage5-fp16-out2/library/gfx1010/Kernels.so-000-gfx1010.hsaco — kernel library only, no librocblas.so; the loader binary is our from-source ~/rocblas-gfx1010-install/lib/librocblas.so). Fix state already on/on.
- 3:18 PM — Rerun job **20261231-151821-wave4-rerun5700** (raw: PC ~/wave4-results-rerun5700/results.jsonl), exit 0, no failures. One serialized job ran both legs:
  - Fix state verified in-job and recorded: power/control = **on** on 0000:07:00.0 and 0000:07:00.1, before and after (no change needed).
  - Device selected **by name**: index 1, "AMD Radeon RX 5700 XT", arch gfx1010:xnack- (asserted in-process).
  - Route live in-process before any measurement: LD_LIBRARY_PATH = ~/rocblas-gfx1010-install/lib : ~/hipblaslt-gfx1010-install/lib : /opt/rocm/lib (ldd confirms librocblas.so.5 → our install, libhipblaslt.so.1 → the seed install), ROCBLAS_LIB_PATH=~/stage5-fp16-out2/library, HIPBLASLT_LIB_PATH=seed library dir. **rocblas_create_handle on the 5700: status 0** through our published library; hipblasLtCreate through the seed install: status 0; a 64³ FP32 sgemm through the handle also completed (gemm status 0, sync err 0). No stock fallback occurred or was needed.
  - Route stated plainly (as in the #28 file): a bandwidth kernel measures card+driver, executed under our stack's environment with our libraries live — it is not a BLAS measurement. The #14 leg ran its binary search in the same process, after the handle existed (job_g2b's fixed algorithm, native size_t).

### Old vs new
- **#28 (5700 bandwidth):** copy 400.1 → **400.5 GB/s** (89.3% → 89.4% of 448 GB/s); write 434.2 → **433.8 GB/s** (96.9% → 96.8%). Within noise of the quarantined numbers, as expected — the route governs which libraries are live in-process, not the memory bus.
- **#14 (5700 allocation):** 7.75 GiB (97.1%) → **7.50 GiB of 7.98 GiB (94.0%)**. One 0.25 GiB search step lower; the rerun process carried live rocBLAS/hipBLASLt handles and had just freed the #28 probe's 2 GiB of buffers, either of which can account for the step. Recorded as measured; no hidden wall either way.
- **#2 (5700 leg):** no new measurement — the section in wave4-2-results.md is rewritten from QUARANTINED to GRADED using the rerun #28/#14 numbers plus #39's compliant FP32 figure (0.74 TF flat through the seed install vs 9.75 TF spec = 7.6%; CU surfaces 40 real vs torch's 20). Verdict of the graded section: the bus and allocation are honest (89–97% / 94.0% of spec); the FP32 gap is a missing-library gap, not silicon.

### Route audit confirmations (from the wave-2/wave-3 records, no PC work)
- **#39: route compliant.** The FP32 ladder was measured through ~/hipblaslt-gfx1010-install (our seed build — the only working route); the system hipBLASLt/rocBLAS were probed only to prove absence, which is the finding itself. (wave2-jobc-results.md)
- **#43: route compliant.** gfx1010's single working cell (FP32 NT, 0.73 TF) was measured through the seed install via Job C's route (bench5700, name-selected device); system-route probes were absence checks; the torch route segfaulted and produced no numbers (recorded as a route failure at the time). (wave3-probes-results.md §#43)

### Files updated in this follow-through
wave4-28-results.md (rerun results + SUPERSEDED line), wave4-14-results.md (5700 row 7.50 GiB / 94.0% + rerun note + SUPERSEDED line), wave4-2-results.md (5700 section graded), wave4-16-results.md ("Bandwidth / allocation ceilings" row: LOCKED → measured-under-the-rule), QUEUE.md (#2/#14/#16/#28 status lines). Nothing posted anywhere.

## Wave 4 follow-through, workstream B (Dec 31, 2026, ~3:20–3:56 PM ET)

The three not-run legs that were runnable on the Linux boot: #21's needle leg, #24's Vulkan leg, #30's 8-session leg. All model loads bounded; VRAM verified back at baseline (166,440,960 B on GPU0) after every sequence (two in-job final readings caught just-exiting processes — 360,431,616 B after needle-A and 3,295,649,792 B after the Vulkan benches — and both were confirmed at baseline, no lingering processes, by the dedicated check jobs 20261231-152556 and 20261231-155220).

### Chronology + jobs
- 3:20 PM — Recon jobs **20261231-152001 / -152012**: agent idle, Linux boot; model file confirmed (Particle-…-Q3_K_M.gguf); HIP source tree is ~/wave4-llama/src (no .git; binary-reported commit 6ea86e8); glslc + Vulkan headers present; vulkaninfo GPU0 = RX 9070 XT.
- 3:20–3:22 PM — Needle harness diagnosis (jobs 20261231-152020, -152059, -152116, -152126, -152141, -152157): this build's llama-cli is the chat-UI front end. First control attempt failed on the harness, not the model — with thinking on, the model rambles through the haystack and truncates; `--no-jinja` breaks its template; `-v` crashes its internal server. Working recipe: `--reasoning-budget 0 -st --simple-io` (generation is then exactly the answer). No HF tokenizer libraries exist on the box, so prompt token counts were measured with the same build's llama-server /tokenize endpoint (CPU-only load, killed before GPU runs). Two needle-A submissions died on a missing `transformers` import before that route was chosen (20261231-152228 / -152234) — no GPU work ran in them.
- 3:23–3:25 PM — Needle-A job **20261231-152305**: control (~500 tok, f16) PASS; all nine 16,384-context cells PASS (prompt 15,530 llama.cpp tokens). Needle code: ZEPHYR-4815.
- 3:26 PM — Needle-B first attempt **20261231-152601** FAILED before any run: the 32k prompt passed via `-p` exceeded the OS per-argument limit ("Argument list too long"). Prompts switched to `-f` file delivery.
- 3:26–3:31 PM — Needle-B job **20261231-152630**: all nine 32,768-context cells PASS (prompt 30,554 tokens). **Needle total: 18/18 + control — KV quantization to q4_0 costs no needle recall on Glimmer at either context or any depth.**
- 3:31–3:34 PM — Bench job **20261231-153057**: the one missing #21 speed cell — q4_0 KV at 32,768: pp 1236.02 t/s, tg 36.81 t/s (−3.2% vs f16), on-pattern.
- 3:34 PM — P30-8 job **20261231-153358** (fetch-back 20261231-153417): 8 sessions, job_s2 p30 protocol mirrored exactly — per-session 19.48–19.71 t/s, aggregate 134.33 t/s (3.99× the 1-session aggregate), per-session cost −46.3%. Knee between 4 and 8.
- 3:34–3:36 PM — Vulkan build job **20261231-153425**: source copied to ~/wave4-llama-vk, cmake -DGGML_VULKAN=ON -DGGML_HIP=OFF, llama-bench built clean (commit 6ea86e8-dirty per cmake). HIP tree untouched.
- 3:36–3:49 PM — Vulkan bench job **20261231-153623** (the submit driver hit its own poll limit and reported TIMEOUT; the job ran to completion agent-side and was read back from /status — no data lost): devices enumerated by name (ggml_vulkan 0 = RX 9070 XT, 1 = RX 5700 XT, 2 = iGPU), 9070 selected via GGML_VULKAN_DEVICE=0. Vulkan FA on/off: pp4096 425.86 / 417.89, pp16384 415.03 / 406.68, tg128 18.94 / 18.89 and 19.09 / 18.83 — **FA is a ~2% no-op on the Vulkan backend, and the lane runs at ~31–32% of HIP prefill and ~50% of HIP decode.**

### Files updated in workstream B
wave4-21-results.md (q4_0 32k speed cell filled + "Needle leg (follow-through, Dec 31)" section), wave4-24-results.md ("Vulkan leg (follow-through, Dec 31)" section), wave4-30-results.md (8-session row + follow-through note), QUEUE.md (#21/#24/#30 lines), this log. Nothing posted anywhere.

## Wave 4 follow-through, workstream C (Dec 31, 2026, ~3:53–4:13 PM ET)

#46 productized: the top-5 rank-window finding built into a working tool ("top5pick") and validated on the 47-shape panel. PC owned exclusively for this workstream; one GPU test at a time; no model loads; nothing posted anywhere.

### Chronology + jobs
- 3:53 PM — Recon (job name top5pick-recon): agent idle, Linux boot; ~/hipblaslt-override/ confirmed present (library/ + TN-EXTENSION.md) so the tool goes beside it at ~/top5pick/; ~/wave4-results-g1/results.jsonl confirmed 743 rows with exactly 47 phase-p46 rows, all mode 34 with full candidate lists. Note: the panel's per-candidate timings live in those mode-34 p46 rows (heuristic workspace allowance 32 MiB), not in "tmi" rows — the panel was extracted from them.
- 3:54 PM — Build+validate job **20261231-155441-top5pick-build-validate**: wrote ~/top5pick/top5pick.cpp (wave4_bench Prob/timeAlgo/refCheck protocol reused verbatim; RX 9070 XT selected by name; TENSILE_AUTO_GSU_ALGO=1), extracted panel47.txt + recorded47.json from the G1 rows, compiled clean with hipcc --offload-arch=gfx1201, smoke shape passed, then ran the full 47-shape panel (each shape: heuristic top-5 timed + pick and chosen FP64-checked). The submit driver hit its own 600 s poll limit and reported TIMEOUT; the job ran to completion agent-side and was read back from /status — no data lost (same pattern as S2f / the Vulkan bench job).
- 4:12 PM — Scoring job **20261231-161231-top5pick-fetch-scores**: **34/47 within 5% of the recorded true best; correctness failures 0/47.** Miss decomposition computed in-job: 9 misses are shapes where the tool chose the recorded-best index itself but measured it 9–22% slower than G1 (pick drift ≈ miss ratio; all 5–123 µs kernels; median pick drift over the panel 1.003).
- 4:12 PM — Within-run check job **20261231-161252-top5pick-withinrun**: wave 4's original accounting recomputed from the G1 rows — W=5 → 44/47, W=8 → 46/47, exact. The 3 within-run structural misses (bf16 NT 512×512×4096, fp16 NN 64×64×65536, fp32 TN 4096×1×4096; true best at heuristic rank 7/7/15) are 3 of the tool's 13 misses; a 4th (fp32 TN 512×128×4096, best at rank 15) passed within-run on the 5% margin and failed across runs at 1.100. The remaining 9 are the drift shapes above. No miss rounded into a pass.
- 4:13 PM — Panel fetch job **20261231-161331-top5pick-fetch-panel**: panel47.txt mirrored to the VM.

### Deliverable + files
- Tool: PC ~/top5pick/ (top5pick.cpp, built binary, panel47.txt, recorded47.json, validation.jsonl, scores47.json). VM mirror: ~/workspace/anychip-probes/top5pick/ (source, README.md with build/usage + integration note, panel47.txt, validation-results.md with the full miss table).
- Integration status: **standalone tool only.** The LD_PRELOAD interposer form (time top-5 on first sight of a shape inside hipblasLtMatmul, cache the winner) is sketched in the README with size/risk (~200–300 lines; algo lifetime/handle affinity, first-call cost in a live workload, cache thread safety) and was not built. No library or launcher on the box was modified.
- Updated: wave4-46-results.md (follow-through section), QUEUE.md (#46 line), this log. Nothing posted anywhere.

## Wave 4 follow-through, posting + #13 scoping (Dec 31, 2026, ~4:15 PM ET)

- **#13 scoped (not run):** the true temporal half-life plan + cost written into wave4-13-results.md — a router top-k dump instrument on the wave-4 llama.cpp build (≤ ~300 lines worst case; possibly tool-side only if that vintage exposes the right eval callback — tensor names/top-k/MoE-layer count marked to-verify on the box), one rebuild, one ≤30-min bounded run (4 workload blocks × 2,048 tokens, temp 0), ~4–7 h total. Verdict: bounded; build it as its own small job on Cory's pick. #13 stays PARTIAL until then. QUEUE #13 line updated.
- **Findings Board (private Space `ai-chip-findings-board`): 10 wave-4 entries added, ids 21–30.** 21 = quantizer trio (#26/#29/#47); 22 = #46 + top5pick tool; 23 = serving legs (#21/#24/#30/#49); 24 = #12/#25; 25 = #48; 26 = GEMM behaviour group (#4/#8/#10/#18/#19/#20); 27 = dead ends (#5/#11/#13/#15/#31); 28 = #16 Lock Audit; 29 = lies census + ceilings incl. the 5700 rerun; 30 = clean negatives (#3/#17/#27/#32). Entries 28 and 29 touch the 5700 XT: both carry the https://github.com/coryord15-ship-it/rx5700xt-rocm link, both use ONLY post-rerun numbers, and 5700 material went nowhere else.
- **GitHub texts prepared, NOT posted:** ~/workspace/anychip-probes/wave4-github-texts.md holds both full verbatim texts with claim packets and gate sign-offs (duplicate search recorded as done Dec 31; the only open gate item is Cory's send go-ahead). Text 1: #46 as a comment on issue #18669 (389 words). Text 2: #48 judged under the gate as a comment on #18669 as well (352 words) — it extends the #37 workspace-flip claim that issue already carries; reasoning recorded in the file. Posting itself runs through Cory's signed-in browser via the parent agent.
- **Wave 4 follow-through complete.** All three workstreams (A reruns, B fixes, C posting prep) landed; the only open items are Cory's calls: the #13 instrument build, the two GitHub sends, and #49's LM Studio leg (Windows boot).
