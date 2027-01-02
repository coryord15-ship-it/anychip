# Discovery Stage — RX 9070 XT (gfx1201) — candidate data types from REAL tensors

Opened: Sat Dec 12, 2026, ~5:40 PM EST (Cory's start word: "Lets start on the 9070xt discovery")
Goal dir: goals/amd-tools-polish-readiness-checker-then-hipblaslt-tool
Job scripts: hidden_files/discovery-9070xt-jobs/
Box work dir: ~/discovery-9070xt/ (on Cory's Linux box)

Discipline (playbook PROBE_RULES, binding):
- The card never grades its own homework: CPU FP64 anchor grades everything.
- Same-session comparisons only for any speed claim.
- One box job at a time; heartbeat lines; 7200 s cap; orphan-pkill preamble.
- Scoring data for this stage = REAL tensors dequantized from Q-tip's Qwen4-35B-A3B UD-Q4_K_M GGUF files ONLY. The synthetic demo distribution is forbidden as scoring input.
- Q-tip is NOT loaded or started by this stage (file reads only).

## INTERIM DROP 0 — stage opened (Dec 12, ~5:40 PM EST)
- Kit grounded: type_sweep.py / format_simulator.py read in full. Incumbent set = brief_incumbents() (fp32, fp16, bf16, fp8_e4m3, fp8_e5m2 by name; int8, int4, mxfp4, mxint8 as specs). Existing house types F4-X1 (f4_e1m2) and B8-X1 (blk_f8_e3m4_b32_fp16) enter as candidates.
- Box agent v1.4-linux: up, idle, sees RX 9070 XT + RX 5700 XT + iGPU.
- Phase 1 job 1 (recon: mounts, python/numpy, GGUF inventory of both shards, gguf-py presence, HIP device order, bypass package) being submitted next.

## INTERIM DROP 1 — recon landed (Dec 12, ~5:42 PM EST)
- /mnt/win-c was already mounted. Shards: 23,664,328,800 B + 11,520,258,240 B. Box python 3.12.3, numpy 1.26.4. gguf-py EXISTS at ~/src/llama.cpp/gguf-py (dequant cross-check available).
- First recon parse failed on a 4 MiB header window (UD metadata is bigger); fixed to 64 MiB, re-ran clean.
- Model shape (from inventory): hidden 2048; 41 blocks (blk.0..blk.40); every 4th layer (3,7,...,39) is full attention (attn_q [2048x8192], attn_k/v [2048x512], attn_output [4096x2048], all Q8_0); other layers carry attn_qkv_gate [2048x12288] Q8_0 (linear-attention layers); MoE experts 256/layer, gate/up [2048x512], down [512x2048]; blk.40 + token_embd are Q5_K; output.weight Q8_0 [2048x248320].
- Dequantizers will be transcribed from the box's own ggml-quants.c (not from memory), then cross-checked against gguf-py per type before any sample is trusted.

## SCOPE EXPANSION — Cory's word, Dec 12, 5:43 PM EST: "Do everything."
This report is now the FULL-GRID stage report. Charter:
- All 52 registry types x every device: RX 9070 XT (gfx1201), RX 5700 XT (gfx1010), Ryzen 9 9900X3D CPU, Radeon iGPU (gfx1036), plus combo rows (cpu+igpu9900; GPU pairings where a route exists).
- Every device measured ALONE first; combos are additional rows, never substitutes.
- Every row filled by measurement with the honest label native / shimmed / emulated / absent. Worst verdict "emulated, and slow" — never skipped. Unmeasurable rows carry the labeled reason.
- Phase 1 discovery ranking decides probe ORDER, not probe membership. Everything gets probed.
- 5700 XT house-type runs (F4-X1/B8-X1 via the working FP16 library path) fold into the grid.
- Grid protocol (fixed now, so every cell is comparable): operands A2048/B2048 are REAL dequantized Qwen4 tensors (token_embd rows / blk.3 attn_q submatrix, FP64); anchor C_ref = A@B in FP64 on CPU; every cell reports rel-RMS error of C vs C_ref and TFLOPS at 2048^3, with same-session native baselines. Emulated cells: operands quantized to the type's grid (kit simulator semantics), dequantized to the carrier dtype, GEMM in the carrier; the route and dequant overhead are stated in the cell evidence.
- Registry grid shape (52 types): 18 floats, 9 ints, 5 block-scaled, 3 complex (complex GEMM protocol), 17 composite ISA types (x86 AVX512/VNNI rows measurable on the Zen 5 CPU by ISA presence + component GEMM; AMX = Intel-only and ARM NEON/SVE/SME/MVE rows get labeled absent-with-reason cells on this hardware — a labeled reason, not silence).

## INTERIM DROP 2 — inventory + dequant sources (Dec 12, ~5:44 PM EST)
- Shard 1 header: 911 tensors. Type counts (corrected ggml enum): F32 335, Q8_0 413, Q4_K 48, Q5_K 66, Q6_K 8, BF16 24 (type30), IQ4_XS 16 (type23), F16 1. NOTE: the recon type map was stale for codes 19+; corrected here (23=IQ4_XS, 30=BF16).
- blk.0 ffn_gate_exps is IQ4_XS (not Q4_K); blk.20 gate exps Q4_K; down exps Q5_K everywhere sampled; token_embd Q5_K; output Q8_0.
- Shard 2 header parse anomaly: my parser reads "1 tensor" for shard 2 — NOT trusted. gguf-py (present on the box) is the authority for split-file tensor location; extraction job cross-checks with it before any byte is dequantized.
- Dequantizer sources transcribed from the box's own ggml-quants.c: get_scale_min_k4, dequantize_row_q4_K, q5_K, q6_K, q8_0 — all printed in full in job02a output (jobs/job02a-output.txt). Q5_K's high-bit masks (u1/u2 shifting by 2 per 64-group) confirmed from source.
- Extraction job (02b) next: gguf-py exploration + dual-path dequant (gguf-py primary, transcribed dequantizers as cross-check; agreement required before samples are trusted), samples + grid operands A2048/B2048/C_ref saved to ~/discovery-9070xt/ on the box.

## INTERIM DROP 3 — Phase 1 extraction DONE (Dec 12, ~5:50 PM EST)
- Agent job python has NO numpy (venv) — jobs re-exec into /usr/bin/python3 (numpy 1.26.4). This guard is now standard for every job in this stage.
- Cross-checks (my ggml-quants.c transcriptions vs gguf-py): Q8_0 rel-RMS diff = 0.000e+00 (bit-exact); Q4_K = 0.000e+00 (bit-exact). Q5_K cross-check path had a numpy broadcast bug in MY checker only ((nb,1)x(nb,) -> (nb,nb)); gguf-py samples unaffected; fix + re-check in job02c. Q6_K cross-check also in job02c.
- Shard-2 anomaly RESOLVED: gguf-py agrees — shard 2 holds exactly 1 tensor; every tensor this stage needs is in shard 1 (912 total in the merged map). The shard-2 tensor gets identified in job02c for the record.
- 13 real-tensor samples on the box (~/discovery-9070xt/samples/), 131,072 values each, float64: embedding Q5_K (rms 0.0108), output Q8_0 (0.0196), attn Q/K/O Q8_0 (0.0253/0.0279/0.0330), linear-attn qkv_gate Q8_0 (0.0298), attn Q Q5_K (0.0280), MoE gate Q4_K (0.0270), MoE down Q5_K x2 (0.0262/0.0263), MoE gate Q5_K (0.0294), MoE gate IQ4_XS (0.0271). Weight RMS ~0.026-0.033 across the transformer body; embedding is tighter (0.0108).
- Grid operands saved: A2048 (token_embd rows 0..2047), B2048 (blk.3 attn_q out-rows 0..2047, transposed), Cref2048 = A@B in FP64 (0.7 s on the 9900X3D; |C| rms 0.012118).
- Next: job02c (fix-ups + Q6_K sample), then job03 — the discovery sweep on the pooled real samples.

## INTERIM DROP 4 — all dequantizers verified; Phase 1 data complete (Dec 12, ~5:52 PM EST)
- Q5_K cross-check (fixed): rel-RMS diff = 0.000e+00. Q6_K cross-check: 0.000e+00. ALL FOUR transcribed dequantizers (Q4_K, Q5_K, Q6_K, Q8_0) are bit-exact vs gguf-py. Samples are trusted.
- Shard 2's single tensor identified: per_layer_token_embd.weight, type 20 (IQ4_NL-class, 0.5625 B/elem), 20.48 billion elements, 11.52 GB — a per-layer embedding store; not needed for this stage's spread (embedding already covered), noted for the record.
- Q6_K lives in ffn_down_exps of layers 32-39; sample extracted (rms 0.0276). Phase 1 sample set is now 14 tensors.
- Next: job03 — discovery sweep (kit embedded, version-pinned) on pooled real samples + per-tensor stability runs.

## INTERIM DROP 5 — Phase 1 DISCOVERY SWEEP DONE (Dec 12, ~6:00 PM EST)
Sweep: 78 candidates + 9 incumbents, pooled real data (425,984 values, 13 tensors), plus per-tensor runs for stability. Full table: ~/discovery-9070xt/sweep_results.json (box). Headline rows (pooled rel-RMS vs FP64 anchor values):

| format | bpv | pooled rel-RMS | per-tensor median |
|---|---|---|---|
| fp16 (incumbent) | 16 | 2.06e-04 | 2.07e-04 |
| f16_e4m11 (candidate) | 16 | 1.18e-04 | 1.17e-04 |
| bf16 (incumbent) | 16 | 1.55e-03 | 1.65e-03 |
| blk_int8el_b16_fp16 | 9.0 | 5.29e-03 | 4.88e-03 |
| blk_int8el_b32_fp16 | 8.5 | 6.41e-03 | 5.77e-03 |
| blk_int8el_b64_fp16 | 8.25 | 7.62e-03 | 6.63e-03 |
| mxint8 (incumbent) | 8.25 | 9.67e-03 | 8.86e-03 |
| **B8-X1 (house, blk_f8_e3m4_b32_fp16)** | 8.5 | **1.118e-02** | 1.149e-02 |
| blk_f8_e4m3_b32_fp16 | 8.5 | 2.263e-02 | 2.312e-02 |
| fp8_e4m3 (incumbent, unscaled) | 8.0 | 2.987e-02 | 2.975e-02 |
| fp8_e5m2 (incumbent, unscaled) | 8.0 | 5.253e-02 | 5.264e-02 |
| blk_int4el_b16_fp16 | 5.0 | 9.525e-02 | 8.897e-02 |
| blk_int4el_b32_fp16 | 4.5 | 1.152e-01 | 1.060e-01 |
| mxfp4 (incumbent) | 4.25 | 1.281e-01 | 1.207e-01 |
| **F4-X1 (house, f4_e1m2 plain)** | 4.0 | **9.849e-01** | 9.980e-01 |

Findings:
1. **B8-X1 is beaten on real data.** At its own 8.5 bpv, blk_int8el_b32_fp16 (INT8 elements, blocks of 32, FP16 scales) posts 6.41e-03 — 1.75x lower error. Even mxint8 beats B8-X1 at fewer bits (8.25 bpv, 9.67e-03). INT elements beat FP8-class elements inside identical block+scale structure: the block scale already handles range, so uniform integer precision wins. The synthetic-born champion does not survive real weights.
2. **F4-X1 is non-functional as a plain float on real weights** (rel 0.985 = noise). Verified not a simulator bug: at weight scale (rms ~0.027), f4_e1m2's grid degenerates to {0, +/-0.5} for |x|<1 (bit-identical scores vs f4_e2m1 confirm both collapse to the same effective quantizer on this data). Plain unscaled sub-8-bit floats are dead on real transformer weights; scaling is not optional. In block form (blk_f4_e1m2_b16_fp16, 5.0 bpv) it still loses to blk_int4el_b16_fp16 (2.05e-01 vs 9.52e-02).
3. **Element pick flips with structure:** as block elements e3m4 beats e4m3 (1.12e-02 vs 2.26e-02 at b32/fp16); as the plain element for generated blocks, e4m3 won the sample pick (range matters unscaled). Both measured, both recorded.
4. **fp32 scores exactly 0.0 error** — correct, not a bug: GGUF-dequantized values are products of FP16 scales and small integers (<= ~21 significand bits), so they are exactly representable in FP32.
5. f16_e4m11 beats fp16 at 16 bits (1.18e-04 vs 2.06e-04): an 11-mantissa/4-exponent split suits weight range better than IEEE's 5/10.

NEW HOUSE CANDIDATES (class-win rule, same rule B8-X1 was recorded under: lowest rel-RMS at <= the house incumbent's bpv in its class, pooled + median agreeing):
- blk_int8el_b32_fp16 -> **B8-X2** (beats B8-X1 at identical 8.5 bpv).
- blk_int4el_b32_fp16 -> **B4-X1** (4.5 bpv; 8.5x lower error than F4-X1's 4.0 bpv plain float; beats mxfp4 at comparable bits).
Recording path: the kit writer's fewest-bits-Pareto rule would pick other rows (it is a cheapest-format rule, not a class-win rule), so these are recorded by explicit amendment in the AMD tools build-state — the alternative path the house file's own note sanctions, and the same class-win basis B8-X1's entry states. X-grade; real_world_tested stays false (F-grade is the full real-world tool's call, not this stage's).

PROBE ORDER for the grid (discovery decides order, not membership):
9070 natives first (fp16, bf16, fp32, tf32, fp64, int8, fp8 e4m3/e5m2 + the FP8 1024^3 pick question), then emulated rows for every remaining GEMM-able registry type, with B8-X2 / B4-X1 / blk_int4el_b16_fp16 / B8-X1 / F4-X1 hardware runs at the head of the candidate queue. Then 5700, CPU, iGPU, combos.

## INTERIM DROP 6 — 9070 XT native cells DONE (Dec 12, ~6:12 PM EST)
Grid protocol: 2048^3, real operands, stock heuristic pick, FP64 anchor grading. Device verified from the run: device 0 = RX 9070 XT (gfx1201); device 1 = 5700 XT; device 2 = iGPU (gfx1036).

| type (9070 XT) | route | TFLOPS | rel-RMS err vs FP64 anchor |
|---|---|---|---|
| fp16 | native hipblasLt | 35.99 | 2.71e-04 |
| bf16 | native hipblasLt | 36.51 | 2.04e-03 |
| fp32 | native hipblasLt | 11.48 | 7.86e-07 |
| fp64 | native rocBLAS dgemm | 0.634 | 0.0 (bit-exact, verified max_abs_diff=0) |
| int8 | native hipblasLt (int32 out) | 76.47 | 7.00e-02 |
| fp8_e4m3 | native hipblasLt (per-tensor scales) | 82.64 | 3.46e-02 |
| fp8_e5m2 | native hipblasLt (per-tensor scales) | 83.17 | 6.90e-02 |
| tf32 | NO native path exposed | — | — |

Notes:
- FP64 bit-exactness is real and explained: operand significands (FP16 scales x small ints) are short enough that FP64 accumulation is exact in any summation order at K=2048.
- TF32: this ROCm 7.2.4 hipblas header does not define HIPBLAS_TF32_TENSOR_OP_MATH at all — no rocBLAS TF32 request is possible; hipblasLt has no TF32 compute type either. tf32 on gfx1201 goes to the emulated set (mantissa-rounded operands + FP32 GEMM) in job05.
- FP16 algo landscape at the grid shape: stock 35.3, best-in-list 39.2 (24 algos) — no large pick artifact here. FP8: stock 81.7-82.6, best 90.7 (algo 16, 1.11x).
- Convention disclosure: the grid's TT buffer convention posts lower FP16 than the card's TN configuration (Dec 11: 117.5 TF TN @2048x4096x2048, prior session). The same convention is used on every device, so grid cells are comparable across devices; orientation sensitivity is itself a measured property of this card (see the FP8 scan).

## FP8 1024^3 QUESTION — ANSWERED (Dec 12, job04 scans)
The Dec 11 figure (~49.6 TF) was measured NN. Full algo scans at 1024^3, both FP8 flavors:
- NN: every algo 46-52 TF (best 51.6 e4m3 / 51.5 e5m2). NOT a kernel-pick artifact — no fast NN kernel exists in the list.
- TN: 100-120 TF (best 119.8). NT: best 88.2. TT: ~58.
Verdict: the slow FP8 number is an ORIENTATION property, not a bad pick. FP8's fast path on gfx1201 is TN (~120 TF at 1024^3, ~2.4x NN). At the grid shape (2048^3) FP8 posts 82.6-83.2 TF with per-tensor scales on real data — 2.3x the grid FP16 cell.

## INTERIM DROP 7 — grid readout integration + Dec 11–12 backfill (Dec 12, ~6:20 PM EST)

**Standing order received (parent, 6:13 PM):** profiles in capability_table format are now the campaign's record — a phase banks only what it promotes into a profile. Backfill done FIRST, before deeper probing.

**Job05 first attempt FAILED on a bug in my own driver** (job 20261212-181304, failed 6:13 PM): `emu_cell` compared a reshaped (2048,2048) quantized array against the flat (4194304,) reference — broadcast ValueError; the unguarded tf32 call then killed the session. Fixed (2D-vs-2D compare inside emu_cell; tf32 call guarded like every other cell) and resubmitted. Own bug, owned.

**Backfill — profiles created in `~/workspace/amd-tools/profiles/`** (only verified measurements; every cell's evidence cites its report file / job id; the retired 157 TF figure recorded NOWHERE):
- **gfx1201 (7 cells):** fp16/bf16/fp32/int8/fp8_e4m3 from the Dec 11 dtype probe matrix (job 20261211-232325-dtype-probes5) + framework gates (job 20261211-232524), merged with this stage's job04 grid cells as the canonical `measured` values; fp64 and fp8_e5m2 from job04 (no Dec 11 cells existed). The fp8_e4m3 cell carries the anomaly note AND its job04c resolution (orientation property: NN 46–52 TF all algos, TN 119.8 TF).
- **gfx1010 (6 cells):** fp16 native (from-source rocBLAS 107/107 shapes, 5.4–5.5 TF correctness-grade plateau, Dec 10; Stage 12 hipBLASLt end-to-end EXACT), fp32 native (Stage 3 verified, max err 3.3e-06, ~2.04 TF correctness-grade), fp64 **absent** (Stage 3: all 4 staged DD kernels fault, "an illegal memory access was encountered" — verbatim in the cell evidence; rocBLAS dgemm to be measured directly by this campaign's 5700 session), int8 native (library file #1, exact gate, 5.18–5.30 TOPS), int4 emulated (via the INT8 path, bit-exact, Dec 9), bf16 shimmed (library file #2, worst rel-RMS 0.0017, 1.29–1.94 TF).
- **gfx1036 (3 cells):** fp32 shimmed (rocBLAS SGEMM exact under HSA_OVERRIDE_GFX_VERSION=10.3.0; torch gate fp32 correct at 0.5 TF), fp16 absent (torch gate returned WRONG answers, maxerr 84.5625), bf16 absent (wrong answers, maxerr 5.957) — from the closed iGPU/Manager project's banked record.
- CPU and combo profiles: not created — the Dec record holds no anchored CPU GEMM dtype cells; the roster lines honestly read 0/52 until this campaign's CPU session.

**Readout after backfill (verbatim from `python3 ~/workspace/amd-tools/grid_progress.py`):**

```
9070 XT (gfx1201): 7/52 measured
5700 XT (gfx1010): 6/52 measured
9900X3D (cpu): 0/52 measured
iGPU (gfx1036): 3/52 measured
cpu+igpu9900 (combo): 0/52 measured
CAMPAIGN: 16/260 - 6%  [#-------------------]
```

Going forward (standing order): every phase drop promotes its measured cells into the profiles, re-runs the readout, and pastes it verbatim. Next: job05 rerun (9070 emulated session) — its cells promote into gfx1201 at completion, then the CPU session.

## INTERIM DROP 8 — 9070 XT ROW COMPLETE (Dec 12, ~6:35 PM EST, successor coordinator)

**Job05 rerun outcome:** job 20261212-181818-discovery-9070-emulated finished DONE — 36 cells, no failures. Full-precision values fetched from the box (job 20261212-183411-discovery-fetch-cells05). 28 of the 36 are registry types and are now promoted into `profiles/gfx1201.json`:

- **26 emulated cells** (quantize-to-grid + dequantize-to-carrier on gfx1201, FP64 anchor): fp4_e2m1, fp6_e3m2, fp6_e2m3, fp8_e4m3_fnuz, fp8_e5m2_fnuz, fp16_arm_alt, tf32, fp80_x87, fp128, decimal32/64/128, int4, uint8, int16, uint16, int32, uint32, int64, uint64, mxfp4, mxint8, mxfp8, mxfp6, nvfp4, complex_fp16. Carrier speeds ride along (fp16 carrier ~36 TF, fp32 ~11.5 TF, fp64 ~0.63 TF).
- **2 native cells:** complex_fp32 (rocBLAS cgemm, 8.59 TF, err 1.11e-06) and complex_fp64 (zgemm, 0.636 TF, err exactly 0.0).
- **17 ISA-composite rows** (x86 AVX512/VNNI/AMX + ARM NEON/SVE/SME/MVE families) labeled **absent-with-reason** on the GPU per the scope-expansion protocol: CPU-ISA features with no GPU instruction path; they are measured where they live (the CPU row; ARM rows absent on every device in this rig).

Honest-error highlights from the emulated session (errors are the point of the grid, not embarrassments):
- Plain unscaled sub-8-bit floats **degenerate on real weights on hardware too**: fp4_e2m1 err 1.000, fp6_e2m3 err 1.000, fp6_e3m2 err 0.998 — the sweep's verdict, confirmed on silicon.
- **Unsigned-int trap:** uint8/uint16/uint32/uint64 via the kit's per-tensor SYMMETRIC quantization post err ~6.41 — symmetric quantization of signed weight data into an unsigned grid saturates half the range (operand rel-RMS 0.711). The semantics, not the card, produce this; the cells say so.
- tf32 emulated (mantissa-rounded + FP32 carrier): 12.52 TF, err 2.71e-04 — the only TF32 route on this stack, now measured.

**Discovery candidates — hardware runs (same job05, emulated via fp16 carrier, gfx1201):**

| candidate | TF | GEMM err vs FP64 anchor |
|---|---|---|
| blk_int8el_b16_fp16 | 35.48 | 6.38e-03 |
| **B8-X2** (blk_int8el_b32_fp16) | 35.42 | 7.46e-03 |
| house B8-X1 (blk_f8_e3m4_b32_fp16) | 35.27 | 1.50e-02 |
| blk_f8_e4m3_b32_fp16 | 35.31 | 3.03e-02 |
| blk_int4el_b16_fp16 | 35.31 | 1.16e-01 |
| **B4-X1** (blk_int4el_b32_fp16) | 35.54 | 1.35e-01 |
| house F4-X1 (f4_e1m2 plain) | 36.70 | 1.000 (degenerate) |
| f16_e4m11 | 11.46 (fp32 carrier) | 2.41e-04 |

The sweep's ordering survives contact with silicon: B8-X2 beats house B8-X1 by 2x on GEMM error at identical bits; f16_e4m11 edges fp16's own grid error (2.41e-04 vs 2.71e-04). All candidate cells ride the fp16 carrier (~35.4 TF) — the carrier is the speed; the format is the error.

**Readout (verbatim, after promotion):**

```
9070 XT (gfx1201): 52/52 measured
5700 XT (gfx1010): 6/52 measured
9900X3D (cpu): 0/52 measured
iGPU (gfx1036): 3/52 measured
cpu+igpu9900 (combo): 0/52 measured
CAMPAIGN: 61/260 - 23%  [#####---------------]
```

**9070 XT row: COMPLETE (52/52).** Next: the 5700 XT session (natives via the from-source rocBLAS + Stage-12 hipBLASLt installs, incl. the never-directly-measured rocBLAS dgemm; then its emulated set), then CPU, iGPU, combos.

## INTERIM DROP 9 — 5700 XT ROW COMPLETE (Dec 12, ~6:46 PM EST)

**Job06 (5700 natives, job 20261212-183623-discovery-5700-natives):** the Stage-12 hipBLASLt install's heuristic returns **cnt=0 for every grid-TT shape tried** (fp16/bf16/fp32/int8/fp8) — its generated library does not cover the grid configuration through the standard heuristic (the Stage-12 seed set was verified on its own ThreadTile seeds; NN was NO_ALGO by design there too). Every native cell therefore came from the from-source rocBLAS via the hipblas frontend (hgrid/dgemm/cgemm/zgemm modes), which is the card's proven library path:

| type (5700 XT) | route | TF | err |
|---|---|---|---|
| fp32 | rocBLAS-1010 GemmEx | 5.344 | 7.86e-07 |
| int8 | rocBLAS-1010 GemmEx (int32 acc) | 4.532 | 7.00e-02 |
| complex_fp32 | rocBLAS-1010 cgemm | 4.013 | 1.11e-06 |
| fp16 | rocBLAS-1010 GemmEx | 2.866 | 2.71e-04 |
| bf16 | rocBLAS-1010 GemmEx (conversion route — stays "shimmed") | 2.696 | 2.04e-03 |
| complex_fp64 | rocBLAS-1010 zgemm | 0.621 | 0.0 |
| **fp64** | **rocBLAS-1010 dgemm** | **0.595** | **0.0** |

**fp64 headline:** the profile's "absent" cell is SUPERSEDED — rocBLAS dgemm on gfx1010 works and is now measured directly (0.595 TF, error exactly 0.0). The absent verdict was only ever about the staged hipBLASLt DD kernels faulting (`an illegal memory access was encountered`); the rocBLAS path the Stage 3 report pointed at delivers. TF32: no native path (headers lack the math mode, same as gfx1201) → emulated. FP8 pair: heuristic refusal recorded verbatim → emulated in job08.

**Job07 (5700 emulated, job 20261212-183852-discovery-5700-emulated):** 34 cells — the full emulated set via the card's own carriers (fp16 carrier 2.87 TF, fp32 carrier 5.57 TF, fp64 carrier 0.60 TF), errors matching the 9070 session's quantization errors to the digit (the format's error is portable; only the carrier speed changes). Candidates on this card: B8-X2 2.867 TF / err 7.46e-03, blk_int8el_b16 2.828 / 6.38e-03, house B8-X1 2.853 / 1.50e-02, B4-X1 2.870 / 1.35e-01, F4-X1 2.888 / err 1.0 (degenerate on this card too), f16_e4m11 5.576 (fp32 carrier) / 2.41e-04.

**Job08 (5700 FP8 pair, job 20261212-184418-discovery-5700-fp8emu):** fp8_e4m3 emulated 2.857 TF err 3.46e-02; fp8_e5m2 emulated 2.854 TF err 6.90e-02 — the 9070's *native* FP8 errors, reproduced on the card with no FP8 hardware. First job under the activity-progress contract extension (progress field live).

**Readout (verbatim, after promotions):**

```
9070 XT (gfx1201): 52/52 measured
5700 XT (gfx1010): 52/52 measured
9900X3D (cpu): 0/52 measured
iGPU (gfx1036): 3/52 measured
cpu+igpu9900 (combo): 0/52 measured
CAMPAIGN: 107/260 - 41%  [########------------]
```

**Both discrete GPU rows: COMPLETE.** Next: the 9900X3D CPU session, then the iGPU session, then combos (cpu+igpu9900; GPU pairings where a route exists).

## INTERIM DROP 10 — CHARTER CORRECTION: ISA ROWS REOPENED (Dec 12, ~7:05 PM EST)

**Cory's ruling (6:58 PM):** the 17 ISA-composite rows closed as "absent-with-reason" on the GPU profiles violated the charter. A data type is an encoding with semantics — element format + accumulation rule — and those semantics can be emulated on any device's carrier pipes and measured like every other emulated type. "No GPU instruction path" describes the instruction, not the data type. Closing rows by argument is exactly the shortcut this project exists to refuse.

**Actions taken:**
1. **REOPENED:** all 17 ISA-composite cells removed from gfx1201.json and gfx1010.json — back to unknown/unmeasured. Standing rule for every remaining device (CPU, iGPU, combos): **no absent-by-argument anywhere.** "Absent" is earned only by a documented failed attempt with the verbatim blocker quoted in the cell's evidence.
2. **Revised readout (verbatim, after the reopening):**

```
9070 XT (gfx1201): 35/52 measured
5700 XT (gfx1010): 35/52 measured
9900X3D (cpu): 0/52 measured
iGPU (gfx1036): 3/52 measured
cpu+igpu9900 (combo): 0/52 measured
CAMPAIGN: 73/260 - 28%  [######--------------]
```

3. **SYNC RULE (Cory, 6:59 PM) — complied:** every promotion now runs the one-shot box sync in the same step (the 20-min cron is a backstop only). This reopening was synced immediately: first attempt FAILED on a chunk-submit confirmation (`FAILED submit of job atsync-000005-c2 could not be confirmed` — the box was busy with the timeout probe), retry on an idle box printed **SYNCED 61b215f66d0594af46628377105bdf3ae774c34d74cf149b8ae4edae75d670d7** with the box reporting the identical hash. The watch page shows 73/260 now, not in 20 minutes.
4. **ISA emulation plan (fast-first order per the 6:54 PM ruling):** each ISA type is measured as an emulation of its semantics — int8-dot rows (VNNI, AMX-INT8, NEON SDOT, ARM dot, MVE) via the card's int8 igrid pipe (int32 accumulation IS the types' accumulation rule); bf16-dot rows (AVX512-BF16, AMX-BF16, ARM bf16 dot) via bf16-grid operands + fp32 carrier; fp16-vector rows via fp16-grid operands + fp32 carrier; fp32-vector rows (NEON/SVE/SME/MVE fp32) via the fp32 carrier on raw operands; fp64-vector rows via the dgemm carrier last (slowest first-out). Same plan on CPU (BLIS carriers) and iGPU.

**CPU session status:** job09 (20261212-184813) died silently after its fp32 cell — no traceback, output stops at 18:48:21. The timeout probe (job09c, heartbeats every 20 s) **survived the full 420 s**, so there is no ~300 s agent budget; the death sits inside job09's ~2-minute silent fp16 block (in-process fault or a silence watchdog — indistinguishable from here). The session was restructured defensively: split into short jobs (09d natives + float emulation, 09e int/MX/candidates, 09f ISA emulations), pre-cell heartbeats before every long block, and the GEMM engine upgraded — the recon showed numpy's OpenBLAS running effectively single-threaded (0.054 TF sgemm regardless of OPENBLAS_NUM_THREADS), while **system BLIS (libblis.so.4) is installed**; 09d mini-benchmarks BLIS vs numpy and names the winner in every cell's evidence. The two cells job09 did bank (fp64 0.027 TF, fp32 0.054 TF, numpy route) will be superseded by the session's consistent engine measurements.

## INTERIM DROP 11 — CPU ROW COMPLETE; ISA EMULATIONS LANDING (Dec 12, ~7:27 PM EST)

**9900X3D CPU row: COMPLETE (52/52)** — jobs 09d (natives + float emulation, 20261212-190808), 09e (int/MX family + candidates, 20261212-191132), 09f (ISA emulations, 20261212-191655). Headline numbers: fp32 native 0.0544 TF, fp64 native 0.0271 TF, complex_fp32 0.0404, complex_fp64 0.0200 (4x flop convention), fp16 shimmed 0.00082 TF (numpy float16 matmul: 20.7 s per GEMM — a conversion shim, honestly labeled), everything else emulated at carrier speed with the same quantization errors every other device posts (fp8_e4m3 3.46e-02, int8 7.00e-02, mxint8 1.12e-02 — the format's error is portable; only carriers differ).

**The CPU stack's honest limits, measured not assumed:** the recon (job09a) showed numpy's OpenBLAS at 0.054 TF sgemm *regardless of OPENBLAS_NUM_THREADS* (effectively single-threaded in this install; 24 cores visible, no cgroup cap). System BLIS (libblis.so.4) is installed, but the BLIS thread is CLOSED with the failure quoted verbatim: diag job09g ran three call conventions (BLAS ABI + Fortran hidden lengths, BLAS ABI + c_char_p, native bli_init/bli_sgemm) — **all three segfaulted, rc=-11**. A compiled-C BLIS caller is the untried route; the CPU cells stand on the numpy route, named in every evidence string. Also from the recon: avx512_bf16 and avx512_vnni flags ARE present in silicon; avx512_fp16 is NOT in the cpuinfo flags; torch is not installed, so no VNNI/BF16 library route exists — the ISA rows were therefore measured as semantic emulations on the CPU's own carriers (job09f), per the charter correction.

**job09's silent death, arbitrated:** the first CPU job (20261212-184813) stopped emitting after its fp32 cell and was found "finished" with no traceback. The timeout probe (job09c, heartbeat every 20 s) **survived the full 420 s** — there is no ~300 s agent budget. The death sits inside job09's ~2-minute silent fp16 block; the restructured session (short jobs, pre-cell heartbeats, single-rep fp16) ran clean. job09's two banked cells were superseded by 09d's consistent-session measurements.

**Candidates are page data now (Cory's tap, 7:16 PM):** `~/workspace/amd-tools/profiles/candidates.json` created — keyed by device id, every candidate hardware run recorded structurally ({name, spec, tf, err, route}): gfx1201 (8, job05), gfx1010 (8, job07 — including blk_int4el_b16 and blk_f8_e4m3_b32, which the tap's list didn't enumerate but the record holds), 9900X3D (8, job09e — its runs landed the same minute as the tap), gfx1036 and combo empty until their sessions run. All figures verified against the stage report tables / fetched cell files before writing. Standing rule adopted: every future candidate run records into candidates.json in the same step as its promotion. Synced in the same step (SYNCED, hash below).

**ISA emulations — 9070 XT row complete again, honestly this time (52/52):** job11e (20261212-192349) measured all 17 reopened rows as semantic emulations: int8-dot rows on the card's int8 pipe at ~76 TF err 7.00e-02 (int32 accumulation IS the types' rule), fp32-vector rows at ~11.5 TF err 7.86e-07, fp16/bf16-grid rows at ~11.5 TF with their formats' errors (2.71e-04 / 2.04e-03), fp64-vector rows at 0.634 TF err 0.0. **Process note:** v1 (job11) silently banked nothing — it used probe1010's mode names (hgrid/igrid) against probe1201, whose source only knows "grid"; unknown modes fall into the probe's synthetic scan branch and write no C file. Diagnosed from the probe source (jobs 11b–11d), fixed by using each probe's real modes; v1 promoted nothing, so no bad data ever reached the profile. The same mode-name trap was waiting in the iGPU job — it is being rewritten to probe1036's real modes (grid/dgemm/cgemm/zgemm) before it runs.

**Activity-file discipline (Cory, 7:19 PM) — complied:** activity.json's device names the device under measurement only. Fetch/collection jobs no longer write activity.json at all (v2 fetch scripts); probe jobs set their own device and flip to "done" at the end.

**Readout (verbatim, after promotions; sync SYNCED e542316f45d3cf3a6c5717dcab1c778a229a00173024541c07878f88d25e434a in the same step):**

```
9070 XT (gfx1201): 52/52 measured
5700 XT (gfx1010): 35/52 measured
9900X3D (cpu): 52/52 measured
iGPU (gfx1036): 3/52 measured
cpu+igpu9900 (combo): 0/52 measured
CAMPAIGN: 142/260 - 55%  [###########---------]
```

**Remaining:** 5700 ISA emulations (job12, running), the iGPU session (49 cells, job10 rewritten for probe1036's real modes + its ISA rows + candidates), then the combo row (cpu+igpu9900, 52) and any GPU-pairing rows the roster defines.

## INTERIM DROP 12 — 5700 XT ROW COMPLETE AGAIN, ISA ROWS MEASURED (Dec 12, ~7:31 PM EST)

Jobs 12 (20261212-192531) + 12b (20261212-192653): all 17 reopened ISA rows on gfx1010 measured as semantic emulations — fp32-vector rows at ~5.52 TF err 7.86e-07, fp16-grid rows ~5.56 TF err 2.71e-04, bf16-dot rows ~5.58 TF err 2.04e-03, fp64-vector rows ~0.60 TF err 0.0 (rocBLAS-1010 carriers). The int8-dot rows needed a second attempt: job12's igrid calls hit the hipblasLt-1010 heuristic wall (**tf=-1**, the same cnt=0 refusal job06 recorded for every Lt mode on the grid shape); job12b remeasured them through the route that produced the card's registry int8 cell — rocBLAS-1010 GemmEx via the hipblas frontend — at 4.60–4.69 TF, err 7.00e-02. Nothing from the failed igrid attempt was promoted.

**Readout (verbatim; sync SYNCED bdc805a5878617d7474aef0279db1188063279fbaca10d33816e83ff048e4da0 in the same step):**

```
9070 XT (gfx1201): 52/52 measured
5700 XT (gfx1010): 52/52 measured
9900X3D (cpu): 52/52 measured
iGPU (gfx1036): 3/52 measured
cpu+igpu9900 (combo): 0/52 measured
CAMPAIGN: 159/260 - 61%  [############--------]
```

Three rows complete. The iGPU session (job10 v2, rewritten to probe1036's real modes) is running; the combo row is the last block after it.

## INTERIM DROP 13 — iGPU STATUS, RECONCILED EXACTLY (Dec 12, ~7:43 PM EST)

Cory's question: the page shows the iGPU LIVE with nothing in progress, activity.json says "done / iGPU session complete," /ping shows no current job, yet gfx1036.json still holds only its 3 old cells and Drop 12 said job10 v2 was running. Here is the exact reconciliation, no varnish:

**Job10 v2 is FINISHED — it ended without banking a single cell.** Three runs, three failures, zero promotions:

1. **job 20261212-192750 (v2 first run): FAILED at the probe build** — the probe1036 compile line was missing `-lhipblaslt` (linker error in `timed_lt`). Banked nothing.
2. **job 20261212-193225 (run b): finished, 0 cells.** The compile was fixed, but under HSA_OVERRIDE_GFX_VERSION=10.3.0 every device reports arch=gfx1030, so the probe's arch-name selection found no "gfx1036" device and every carrier attempt returned nothing. The job wrote an EMPTY cells file.
3. **job 20261212-193428 (run c): finished, 0 cells.** Device selection fixed (HIP_VISIBLE_DEVICES=2 — the probe then sees exactly the iGPU), but every GEMM route failed (verbatim below), so again no usable carriers and an empty cells file.

**Why activity.json says "session complete": that text is wrong, and it is my job script's fault.** The script writes "iGPU session complete" / state "done" unconditionally at its end — including the runs where the preamble found zero usable carriers and the session measured nothing. The activity file is reporting that the *script* ended, not that the *session* succeeded. The diagnostic jobs since then deliberately do not touch activity.json (the 7:19 PM discipline), so the stale line has stood uncorrected. The profile is the truth: **gfx1036 = 3/52, unchanged; no iGPU session has banked anything yet.**

**Why the carriers failed (verbatim from diag job 20261212-193613):**
- hipblasLt grid mode: `rocblaslt error: Cannot read "/opt/rocm/lib/hipblaslt/library/TensileLibrary_lazy_gfx1030.dat": No such file or directory` — stock hipblasLt ships no gfx1030/gfx1036 library.
- rocBLAS dgemm: `rocBLAS error: Cannot read /home/cory/rocblas-gfx1036-install/lib/rocblas/library/TensileLibrary.dat: No such file or directory for GPU arch : gfx1030` → `Aborted (core dumped)`. Under the override the loader asks for gfx1030 tensile data; both the gfx1036 install (per-arch subdir layout) and the combo install (lazy gfx1036/gfx1201 files only) lack a gfx1030 set. Two fixes were tried in the project-owned combo install: symlinking `TensileLibrary_lazy_gfx1030.dat` to the gfx1036 file, then a full sweep (141 gfx1036→gfx1030 symlinks). Both got past the first error and died at the next one, verbatim: `hip error code: 'hipErrorFileNotFound':301 at /home/cory/src/rocm-libraries/projects/rocblas/library/src/tensile_host.cpp:1175`. The rocBLAS-under-override route is walled there for now; the symlinks remain in the combo install (reversible, project-owned prefix only — stock /opt/rocm untouched).

**The next route is the proven one:** December's iGPU measurements (the source of the 3 backfilled cells) ran through a **torch venv's bundled rocBLAS**, which carries genuine gfx1030 tensile data. The box has several torch venvs (gpu-venv, venv-torch62, torch1201-venv, a source build at ~/src/pytorch); the next job identifies the working one and runs the iGPU carriers through torch under the same override. That job will write activity honestly — device under measurement, and "done" only alongside banked cells.

**Readout (unchanged since Drop 12 — correctly, because nothing has banked):**

```
9070 XT (gfx1201): 52/52 measured
5700 XT (gfx1010): 52/52 measured
9900X3D (cpu): 52/52 measured
iGPU (gfx1036): 3/52 measured
cpu+igpu9900 (combo): 0/52 measured
CAMPAIGN: 159/260 - 61%  [############--------]
```

## INTERIM DROP 14 — iGPU ROW COMPLETE (52/52); FOUR ROWS DOWN (Dec 12, ~7:57 PM EST)

**The iGPU session banked everything** — jobs 10l (20261212-194448-discovery-igpu-torch, 61 cells) + 10m (complex trio, 20261212-195102), all promoted, candidates recorded into candidates.json, sync SYNCED f953c281ca610e5306aa76de0449091dbcef9a133fa7f3f8d271257cdac1acc9 in the same step. This closes the gap Drop 13 reconciled: the activity file's "session complete" line is now true, with 61+3 banked cells behind it.

**The route that worked** is December's proven one: venv-torch62 (torch 2.5.1+rocm6.2) under HIP_VISIBLE_DEVICES=2 + HSA_OVERRIDE_GFX_VERSION=10.3.0 — torch's bundled rocBLAS carries genuine gfx1030 tensile data (scan job 20261212-194207). Carriers: fp16 0.989 TF, fp32 0.517 TF, fp64 0.0335 TF.

**Verdicts that supersede the backfill (all three old cells replaced by in-session measurements):**
- **fp32: shimmed, 0.517 TF, err 7.85e-07** (grid-protocol measurement, same route class as the 0.5 TF backfill).
- **fp16: shimmed, 0.988 TF, err 3.41e-04** — torch fp16 matmul is SANE in this stack. The backfilled "absent" rested on the closed project's gate (maxerr 84.5625); that gate does not reproduce here, and the cell now records the measurement with the gate quoted as superseded.
- **bf16: shimmed, 0.298 TF, err 2.63e-03** — a real library conversion path (no bf16 hardware on RDNA2); the backfilled absent (gate maxerr 5.957) likewise superseded. The same session's fp16-carrier emulation measured 0.989 TF / err 2.05e-03 and is recorded in the cell's evidence as the alternate route.
- **fp64: native, 0.0335 TF, err exactly 0.0** — new measurement, no backfill existed.
- **Complex trio: emulated via real/imag decomposition** (fp32 0.505 TF err 7.86e-07; fp64 0.0335 err 0.0; fp16 0.505 err 2.60e-04) — because **torch's native complex matmul is broken on this arch in this stack**, verbatim from job10l: complex64 err 0.7837907074776698, complex128 err 0.7837907074773967 (identical deterministic error at both precisions — a bundled-rocBLAS cgemm/zgemm defect on gfx1036, quoted in all three cells' evidence).

Everything else emulated at carrier speed with the canonical per-format errors (fp8_e4m3 3.46e-02, mxint8 1.12e-02, int8 7.00e-02 — the iGPU posts the same format errors as every other device; only its carrier speeds differ). ISA rows measured as semantic emulations on its carriers, per the charter correction.

**Readout (verbatim):**

```
9070 XT (gfx1201): 52/52 measured
5700 XT (gfx1010): 52/52 measured
9900X3D (cpu): 52/52 measured
iGPU (gfx1036): 52/52 measured
cpu+igpu9900 (combo): 0/52 measured
CAMPAIGN: 208/260 - 80%  [################----]
```

**Remaining: the combo row only** (cpu+igpu9900, 52 cells + its candidate runs) — measured as its own device in its own session: concurrent paired GEMMs (one 2048³ per side per round, CPU numpy carriers + iGPU torch carriers), aggregate throughput, worst-side error.

## INTERIM DROP 15 — FINAL: CAMPAIGN COMPLETE, 260/260 (Dec 12, ~8:05 PM EST)

**The grid is done.** Job13 (20261212-195345-discovery-combo-session, 60 cells) promoted into profiles/cpu+igpu9900.json, combo candidates recorded into candidates.json, sync SYNCED 90becdfccbd6c55271b58eb5bbf1fd82641e29f80456183e24d7469480ebc054 in the same step. (Profile-format note: the combo profile carries kind "cpu" because the capability_table validator accepts only gpu/cpu; the roster matches the combo line by the '+' in its device id, and the profile's source text states it is the combo device.)

**Readout (verbatim, final):**

```
9070 XT (gfx1201): 52/52 measured
5700 XT (gfx1010): 52/52 measured
9900X3D (cpu): 52/52 measured
iGPU (gfx1036): 52/52 measured
cpu+igpu9900 (combo): 52/52 measured
CAMPAIGN: 260/260 - 100%  [####################]
```

**Combo findings.** The pair (CPU numpy + iGPU torch, concurrent paired 2048^3 GEMMs, aggregate = 2 problems / joint wall, worst-side error) posts: fp16-class cells ~1.11-1.35 TF aggregate; fp32-class 0.78-0.84 TF; fp64-class 0.063-0.066 TF. Every format error matches the single-device rows (the format's error is portable; only speed changes) — including F4-X1 degenerate at 1.0 and the unsigned-saturation trap at ~6.41.

**One discovery worth its own line:** the combo session's CPU side ran on the venv-torch62 numpy stack, whose sgemm is properly threaded (~0.55 TF) — versus the system-python stack the CPU row measured (0.054 TF, effectively single-threaded, with the BLIS route segfaulting on all three ctypes conventions in diag job09g). The CPU row's cells honestly name their stack, so both numbers stand as labeled routes; a future re-run of the CPU row under the venv stack would supersede its speeds. Flagged here, not silently merged.

**Campaign close-out.** All 260 cells measured on real Qwen4 operands against the CPU FP64 anchor; zero absent-by-argument cells anywhere (the charter correction held to the end — the only "absent" verdicts ever written were backfills, and every one was superseded by an in-session measurement). House-candidate ordering held on all five devices: blk_int8el_b16 (6.39e-03) < B8-X2 (7.46e-03) < B8-X1 (1.50e-02) < blk_f8_e4m3_b32 (3.03e-02) < blk_int4el_b16 (1.16e-01) < B4-X1 (1.35e-01) < F4-X1 (1.0, degenerate); f16_e4m11 (2.41e-04) beats fp16's own grid error on every device. All house types remain X-grade — Authenticated (end-to-end real workload) is the only rung that earns an F grade, and that campaign has not run.

Walls banked verbatim in cell evidence along the way: the gfx1201 FP8 orientation property (NN has no fast kernel; TN 119.8 TF), the 5700's hipblasLt heuristic wall (cnt=0 on grid-TT; rocBLAS frontend instead), the iGPU rocBLAS-under-override tensile wall (tensile_host.cpp:1175 hipErrorFileNotFound after a 141-symlink sweep), torch's broken complex matmul on gfx1036 (identical deterministic err 0.7838 at both precisions), the CPU BLIS ctypes segfault (rc=-11, three conventions), and OpenBLAS's effective single-threading in the system stack.
