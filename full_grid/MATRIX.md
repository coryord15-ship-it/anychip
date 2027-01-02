# AnyChip Full-Grid Matrix

State per question family x format group x processor. States: graded result /
WONT + error / EMULATED + grade / NO PATH / pending. Updated with every batch.
Run: feat/full-grid-run-20270102, stock ROCm 7.2.4. AI-assisted (Muse).

Legend: processors 9070 = RX 9070 XT (16 GB), 5700 = RX 5700 XT (8 GB),
iGPU = 9900X3D integrated (shared RAM), CPU = 9900X3D (system RAM).

## Per-format totals (GRID-RULES S15, Cory Jan 2 2027 — full cross product)

Every idea on the 2,000-question list runs on every format. Every format's
total is 2,000 ideas — here, on the board, everywhere. No applicability
trimming, no format excused from a question; a question that does not fit a
format still gets its attempt and the outcome (RUNS / WONT / EMULATED /
NO PATH) is the record. All earlier applicable-totals figures (1,913 /
1,831 / 1,762 / 1,512 / 1,900 and the ~101,000 grid estimate built on them)
are VOID.

| Format | Total | Done (counted) | State |
|---|---|---|---|
| FP8 (E4M3/E5M2) | 2000 | 1852 | campaign complete (hand-run); ~148 carry into grid |
| BF16 | 2000 | 277 | FOCUS FORMAT (S14) — lanes grouped, draining first |
| FP16 | 2000 | 90 | pending its turn |
| GGUF block-scaled | 2000 | 51 | pending its turn |
| All other formats (roster in FULL-GRID-RUN.md, GRID-RULES order) | 2000 each | counted in family tables / lane logs below | pending their turns |

Focus order (S14): BF16 first, then the roster in GRID-RULES.md order;
FP8's remaining cells close out on their turn like any other remainder.

## RX 9070 XT

| Family | Plain floats (fp64/32/16, bf16, tf32) | FP8 (e4m3/e5m2) | Integers (int64/32/16/8, uint8) | Block-scaled (MX/NV) | Odd splits / sub-4 |
|---|---|---|---|---|---|
| Attempt census | graded (lanes J, N) | graded (lanes J, N) | graded (lanes J, M, W) | graded: native WONTs recorded + GPU emu deep (lane AA1, 24 cells) | GPU emu deep graded (lane AB2 odd splits, lane AB6 sub-4) |
| Orientation NN/NT/TN/TT | graded 1024 + 4096 (lanes N, Y) | graded (lane N); 8192 orientations: NT graded, NN/TN/TT WONT 'Only multiplication of row-major and column-major matrices is supported by cuBLASLt' (lane AB4) | partial (lane W) | pending | n/a |
| Size ladder / massive | 4096 timed (lane R); massive graded (lane Z1, 11 cells, death sizes recorded) | 4096 timed (lane R); deep graded (lane Z5, 10 cells); 12288 graded NT (lane AB4: e4m3 182.4, e5m2 183.5 TFLOP/s) | 1024/2048 (lane W) | timed 2048/4096 emu (lane AA1) | pending |
| Timing depth (reps) | graded (lanes R, Y) | graded (lane R) | graded (lane W) | graded emu (lane AA1) | graded (lane AB6) |
| Error grade vs layer-0 | proxy graded (lane R) | proxy graded (lane R); deep grade (lane Z5) | pending | EMULATED graded (lanes T, AA1) | EMULATED (lanes V, Z6); GPU track graded (lane AB6) |
| Float specials | graded (lane Q) | graded (lane Q) | n/a | pending | pending |
| Rotation axis (<=4 bit + FP8) | n/a | e4m3 graded (lane Z5); e5m2 graded (lane AB4: rot == norot, sign-flip rotation exact for e5m2) | pending (lane Z6) | 4-bit graded (lane AA1) | pending (lanes Z6, AB6) |

## RX 5700 XT

| Family | Plain floats | FP8 | Integers | Block-scaled | Odd splits / sub-4 |
|---|---|---|---|---|---|
| Attempt census | WONT: torch segfault rc=139 (lanes I, K, X1) | WONT: segfault rc=139 (lanes I, K, X1) | WONT: segfault rc=139 (lanes I, K, X1) | isolated attempts done (lane AA2, 0 graded cells - attempts on record) | pending attempt |
| Massive ladder | isolated attempts done (lane Z3, 0 graded cells) | done (lane Z3) | done (lane Z3) | pending | pending |
| Emulation track | EMULATED graded vs fp64 (lane P) | EMULATED graded (lane P) | EMULATED graded (lane P) | EMULATED (lane T) | EMULATED (lanes V, Z6) |

## iGPU

| Family | Plain floats | FP8 | Integers | Block-scaled | Odd splits / sub-4 |
|---|---|---|---|---|---|
| Attempt census | WONT: segfault rc=139 (lanes G2, L, X2) | WONT: segfault rc=139 (lanes L, X2) | WONT: segfault rc=139 (lanes L, X2) | isolated attempts done (lane AA3, 0 graded cells - attempts on record) | pending attempt |
| Massive ladder | isolated attempts done (lane Z4, 0 graded cells) | done (lane Z4) | done (lane Z4) | pending | pending |
| Emulation track | EMULATED graded vs fp64 (lane P) | EMULATED graded (lane P) | EMULATED graded (lane P) | EMULATED (lane T) | EMULATED (lanes V, Z6) |

## CPU (9900X3D)

| Family | Plain floats | FP8 | Integers | Block-scaled | Odd splits / sub-4 |
|---|---|---|---|---|---|
| Attempt census | graded (lanes H, O, U) | WONT no dtype -> emulation | graded attempts (lane O); deep graded (lane AB3, 13 cells) | EMULATED deep graded with rotation (lane AA4, 24 cells) | EMULATED (lanes V, Z6) |
| Size ladder / massive | 4096 graded (lanes S, U); 8192 graded (lane Z2, 8 cells, 5613.6 s) | emu deep graded (lane AB5) + massive 16384/12288 timed (lane AC1, ~1.43-1.48 TFLOP/s fp32 carrier) | 4096 attempts graded (lane AB3) | graded (lane AA4) | pending |
| Layer-0 anchors | FP128/FP80 graded (lanes I-tails, AA6: 3 cells) | n/a | n/a | n/a | n/a |

## GGUF storage types (CPU emulation vehicle)

| Family | Types | State |
|---|---|---|
| Vehicle v1 graded 1024 | q4_0 q4_1 q5_0 q5_1 q8_0 q8_1 q2_k q3_k q4_k q5_k q6_k iq4_nl | graded (lane AA5, 15 cells); 2048 graded (lane AB1) |
| Vehicle v2 graded 1024 | iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs tq1_0 tq2_0 | graded (lane AB1, vehicle-v2 approximations on record) |

Cells done (state.json): 494 at 2027-01-02T11:48Z. Batch 7 complete: Z1 11, Z2 8, Z3 0, Z4 0, Z5 10, Z6 16 cells.
Batch 8 complete 2027-01-02T11:45Z: AA1 24, AA2 0, AA3 0, AA4 24, AA5 15, AA6 3 cells. Driver exited on drain (pre-upgrade driver); relaunched 11:43Z to run AA lanes, drained again 11:45Z.
Batch 9 complete 2027-01-02T11:47Z: AB1 22, AB2 15, AB3 13, AB4 6, AB5 5, AB6 18 cells. Batch 9 also upgraded the driver to the idle-poll version (watches queue.json, self-starts staged lanes).
Batch 10 complete 2027-01-02T11:48Z: AC1 2 cells (CPU FP8 emu massive rungs).
Batch 11 (lanes AD1-AD5) queued 2027-01-02 ~06:52 ET: AD1 5700/iGPU isolated scaled_mm + int_mm attempts, AD2 CPU massive orientations 8192/16384, AD3 9070 plain-float orientations at 8192, AD4 GGUF deep at 4096 + rotation, AD5 CPU fp16/bf16 slow-path depth (the Z2 long pole, measured).
Batch 11 progress 2027-01-02T12:13Z: AD1 0, AD2 13, AD3 12, AD4 10 cells done; AD5 running. Cells done (state.json): 529. FINDING (lane AD5, in progress): CPU fp16 TT orientation at 4096 took 284.1 s (0.00048 TFLOP/s) vs NT at 0.385 TFLOP/s — an ~800x orientation cliff on the CPU fp16 slow path.
Batch 12 (lanes AE1-AE6) queued 2027-01-02 ~07:15 ET: AE1 9070 fp64 orientations at 8192 + TF32 on/off deep 4096/8192 with error grade, AE2 CPU GGUF emu massive (q4_0/q8_0/q4_k at 8192, q2_k/iq4_nl at 4096), AE3 5700/iGPU emulation-track block-scale + FP8 depth at 2048/4096 (native WONT on record), AE4 CPU integer massive (int32/int64 8192, int16/int8/uint8 4096) + exactness grades, AE5 9070 exact error grade at 4096 vs fp64 + denormal/FTZ probe, AE6 5700/iGPU isolated TF32 + fp64 attempts at 4096/8192.


## Batch 13 (lanes AF1-AF6, queued 2027-01-02 ~07:50 ET)

- AF1 9070 float-specials depth 2048 (fp16/bf16/fp32 x NaN/Inf/mixed) — pending
- AF2 CPU float-specials reference 1024/2048 (fp32/fp64) — pending
- AF3 5700/iGPU isolated specials attempts 1024/2048 — pending
- AF4 CPU odd-split emu depth 4096 (mantissa-truncation splits) — pending
- AF5 9070 integer deep 4096 (_int_mm + int32 attempts) — pending
- AF6 CPU long-float anchors depth (float128 timed 1024/2048 + grade) — pending
- Batch 12 complete 2027-01-02T12:42Z: AE1 8, AE2 5, AE3 20, AE4 7, AE5 5, AE6 0 cells. Cells done (state.json): 581 at 2027-01-02T12:42Z.


## Batch 14 (lanes AG1-AG6, queued 2027-01-02 ~08:20 ET)

- AG1 5700/iGPU isolated HIP vehicle check fp16 4096 — pending
- AG2 CPU FP8 emu depth round 2 (graded 4096, e5m2 timed 8192) — pending
- AG3 9070 FP8 emu track depth (graded 2048, timed 4096/8192) — pending
- AG4 CPU TF32 emu track depth (graded 4096, timed 8192) — pending
- AG5 GGUF massive round 2 (q4_1/q6_k 8192, q5_0/q3_k 4096) — pending
- AG6 CPU integer orientations depth (int32/int64 NT/TN/TT 4096) — pending
- Batch 13 complete 2027-01-02T12:46Z: AF1 9, AF2 8, AF3 0, AF4 4, AF5 2, AF6 3 cells. Cells done (state.json): 607 at 2027-01-02T12:46Z.


## Batch 15 (lanes AH1-AH6, queued 2027-01-02 ~08:25 ET)

- AH1 CPU massive orientations 16384 (fp32 NT/TN/TT, fp64 NN) — pending
- AH2 CPU GGUF top rung q4_0/q8_0 graded 16384 — pending
- AH3 9070 massive fp16/bf16 12288/16384 — pending
- AH4 CPU long-float top rung float128 timed 4096 + grade — pending
- AH5 CPU odd-split emu 8192 (4 splits graded) — pending
- AH6 integer massive 8192 (9070 _int_mm, CPU int64/int32) — pending
- Batch 14 staged 2027-01-02T13:14Z (commit d1f8e5d); AG1 0, AG2 3, AG3 6, AG4 2, AG5 4 cells by 13:15:48Z, AG6 running. AG1 note: isolated fp16 GEMM on 5700 XT and iGPU returned 0 RUNS (contained per card), consistent with the stock-torch GEMM segfault record on those cards. Cells done (state.json): 622 at 2027-01-02T13:15Z.


## Batch 16 (lanes AI1-AI6, queued 2027-01-02 ~08:50 ET)

- AI1 5700/iGPU emulation-track plain floats at 8192 graded — pending
- AI2 block-scale emu massive 8192 (MX e4m3/e5m2/fp16-scale) — pending
- AI3 sub-4 rotation depth int2/int3/e2m1 rot vs norot 4096 — pending
- AI4 9070 TF32 on/off deep 8192 with grade — pending
- AI5 CPU fp64 massive 16384 NN/NT + fp32 TT (long lane) — pending
- AI6 9070 FP8 massive NT 16384 e4m3/e5m2 — pending
- Batch 14 complete: AG1 0, AG2 3, AG3 6, AG4 2, AG5 4, AG6 6 cells (331.2s). Batch 15 complete: AH1 4, AH2 2, AH3 4, AH4 2 (392.5s), AH5 4, AH6 3 cells. Cells done (state.json): 647 at 2027-01-02T13:31Z, queue drained, driver idle-poll alive.


## Batch 17 (lanes AJ1-AJ6, queued 2027-01-02 ~09:15 ET)

- AJ1 GGUF rotation depth q4_0/q8_0 rot vs norot graded 4096 — pending
- AJ2 CPU sub-4 massive int2/int3/e2m1 graded 8192 — pending
- AJ3 9070 odd-split massive E1M6/E2M5/E3M4 timed 8192, graded 4096 — pending
- AJ4 5700/iGPU emu specials fp16/bf16 NaN/Inf at 4096 — pending
- AJ5 FP8 scale granularity e4m3 per-tensor/per-row/block32 graded 4096 — pending
- AJ6 CPU massive round 3 fp32 NN/NT + fp16 NN at 16384 (long lane) — pending
- Batch 16 complete: AI1 3, AI2 3, AI3 6, AI4 2, AI5 3, AI6 2 cells. Cells done (state.json): 666 at 2027-01-02T13:46Z, queue drained, driver idle-poll alive.


## Batch 18 (lanes AK1-AK6, queued 2027-01-02 ~09:50 ET)

- AK1 9070 FP8 orientation massive round 2 e4m3/e5m2 TN/TT timed 8192, graded 4096 — pending
- AK2 CPU GGUF massive round 2 q4_0/q8_0 graded 8192, timed 16384 — pending
- AK3 5700/iGPU emu int depth int8/int4 NN/NT graded 4096 — pending
- AK4 Block-scale rotation axis e4m3 block32 rot vs norot graded 4096 — pending
- AK5 CPU TF32 emulation massive graded 8192, timed 16384 (long lane) — pending
- AK6 5700/iGPU isolated bf16 GEMM attempts at 4096 — pending
- Batch 17: AJ1 4, AJ2 3, AJ3 3, AJ4 6, AJ5 3 cells done rc=0; AJ6 CPU massive round 3 still running at batch-18 staging. Cells done (state.json): 685 at 2027-01-02T14:42Z, driver alive, heartbeat fresh.

## Batch 19 (lanes AL1-AL6, queued 2027-01-02 ~10:20 ET)

- AL1 9070 int massive orientations _int_mm 8192/16384 + int32 NN/TN 8192 — pending
- AL2 CPU odd-split top rung E1M6/E2M5/E3M4/E6M1 graded 8192, timed 16384 — pending
- AL3 5700/iGPU emu sub-4 rotation int2/int3/e2m1 rot vs norot graded 8192 — pending
- AL4 9070 FP8 FNUZ attempts round 2 e4m3fnuz/e5m2fnuz NN/NT + _scaled_mm attempts — pending
- AL5 5700/iGPU isolated fp32 GEMM attempts at 4096 — pending
- AL6 CPU fp16 diagnostic rung: grade 2048, timed 8192, thread count (AJ6 long-pole probe) — pending
- Batch 18 AK1-AK6 pending behind AJ6 at staging. AJ6 status: fp32 NN/NT at 16384 done (1.41 TFLOP/s each, 6.2s); fp16 NN 16384 still running ~58 min at staging — /proc shows state R, ~1 core busy (load 1.01, 35 threads): torch CPU fp16 GEMM is effectively single-threaded, that is the long pole. Cells done (state.json): 685 at 2027-01-02T15:13Z, driver alive, heartbeat fresh.

## Batch 20 (lanes AM1-AM6, queued 2027-01-02 ~10:50 ET)

- AM1 9070 bf16 massive orientations round 2 NT/TN/TT timed 16384, NN graded 4096 — pending
- AM2 CPU GGUF rotation at 8192 q4_0/q8_0/q4_1-style rot vs norot graded — pending
- AM3 emu block-scale specials/granularity block32/block16/per-tensor graded 4096 + NaN/Inf propagation — pending
- AM4 5700/iGPU isolated fp16 GEMM attempts at 8192 — pending
- AM5 CPU int64 massive 16384 int64/int32 NN timed, int64 grade 4096 — pending
- AM6 9070 fp32 massive orientations NT/TN/TT timed 16384, NN graded 4096 — pending
- Batches 18-19 (AK1-AK6, AL1-AL6) pending behind AJ6 at staging. AJ6 status: CPU massive round 3, fp32 NN/NT at 16384 done earlier (1.41 TFLOP/s each); fp16 NN 16384 still running ~88 min at staging — torch CPU fp16 GEMM effectively single-threaded (102% CPU, load 1.00), alive and computing, not hung. Cells done (state.json): 685 at 2027-01-02T15:42Z, driver alive, heartbeat fresh.

## Batch 21 (lanes AN1-AN6, queued 2027-01-02 ~11:10 ET) — BF16 FOCUS BATCH (GRID-RULES S14)

- AN1 9070 bf16 orientations 8192 NN/NT/TN/TT timed + NN graded 8192 — pending
- AN2 9070 bf16 specials 4096 NaN/Inf/mixed — pending
- AN3 CPU bf16 orientations 8192 + grade 2048 — pending
- AN4 5700/iGPU isolated bf16 attempts 8192 — pending
- AN5 emu bf16 track graded 8192 + rotation attempt 4096 — pending
- AN6 9070 bf16 death ladder 20480/24576 — pending
- Queue reordered this batch per S14: unrun BF16 lanes (AK6, AM1, AN1-AN6) lead the unrun tail; the running lane (AJ6) was not disturbed. Non-BF16 unrun lanes (AK1-AK5, AL1-AL6, AM2-AM6) follow in their prior relative order.

## Batch 22 (lanes AO1-AO6, queued 2027-01-02 ~11:20 ET) — BF16 FOCUS BATCH (GRID-RULES S14)

Results recorded from batch 20/21 lanes (logs on PC):
- AJ6 CPU massive round 3 FAILED rc=-15 after 6475.5s — killed per GRID-RULES S16 (single-threaded fp16 16384 hostage, ~1 thread at 100%, 0% GPU). Its fp16 16384 cell is NOT closed; it is owed via the chunked multi-core CPU path (S16.2 standing lane, FP16 block).
- AK6 isolated bf16 4096: 5700 XT WONT rc=-11, iGPU WONT rc=-11 (segfault contained). 2 cells.
- AM1 9070 bf16: NN grade 4096 err 0.028388; NT 16384 15.254 TFLOP/s, TN 16384 15.604, TT 16384 8.341 (1 rep each) — 16384 orientation collapse vs ~119 TFLOP/s at 8192; AO1 re-checks with 3 reps. 4 cells.
- AN1 9070 bf16 8192: NN grade err 0.025936; NN 114.220 / NT 119.508 / TN 120.919 / TT 117.825 TFLOP/s (3 reps). 5 cells.
- AN2 9070 bf16 specials 4096: nan-row nan_out=4096, inf-row nan_out=4096, mixed nan_out=4097 inf_out=8189. 3 cells.
- AN3 CPU bf16: NN grade 2048 err 0.029896; 8192 NN 4.1366 / NT 5.3097 / TN 5.3288 / TT 5.3095 TFLOP/s. 5 cells.
- AN4 isolated bf16 8192: 5700 XT WONT rc=-11, iGPU WONT rc=-11. 2 cells (native WONT on record; emulation track graded in AN5).
- AN5 emu bf16: graded 8192 err 0.026967 (0.8s); rotation attempt 4096 rot=False err 0.028637, rot=True err 2.017078 (rotation as coded is not error-neutral for plain bf16 GEMM — attempt outcome recorded per S15). 3 cells.
- AN6 9070 bf16 death ladder: NN 20480 57.828 TFLOP/s, NN 24576 106.630 TFLOP/s (1 rep) — no death size reached on this ladder. 2 cells.
- BF16 counted total: 96 -> 122.
- Also completed since batch 21 note: AK1 FP8 orient r2 (4 cells), AK2 CPU GGUF r2 (2), AK3 emu int depth (4), AK4 block-scale rotation e4m3 (2), AK5 CPU TF32 massive (1), AL1 9070 int massive (2), AL2 CPU odd-split 16384 (4), AL3 emu sub-4 rotation 8192 (6), AL4 9070 FNUZ r2 (4), AL5 isolated fp32 (2). AL6 CPU fp16 diagnostic was still running at batch-22 staging; its result lands in the next note.

Batch 22 lanes (all BF16 focus, pending):
- AO1 9070 bf16 16384 orientation re-check 3 reps + NT 12288/20480 — pending
- AO2 9070 bf16 rectangular GEMMs graded + timed — pending
- AO3 CPU bf16 16384 chunked row-blocks (S16) + grade 4096, threads recorded — pending
- AO4 emu bf16 specials 4096 (NaN/Inf propagation through truncation emulation) — pending
- AO5 CPU bf16 long-K graded + timed, threads recorded — pending
- AO6 9070 bf16 batched bmm + NN 8192 stability 10 reps — pending
- Queue reordered per S14: unrun BF16 lanes (AO1-AO6) lead the unrun tail; running lane AL6 not disturbed; non-BF16 unrun (AM2-AM6) follow.

## Batch 23 (lanes AP0-AP6, queued 2027-01-02 ~11:47 ET) — BF16 FOCUS BATCH (GRID-RULES S14)

Results recorded from batch 22 lanes + AM2-AM5 (logs on PC):
- AO1 S18 CHECK-UP #1 VERDICT: ARTIFACT. AM1's 9070 bf16 16384 collapse (NT 15.254 / TN 15.604 / TT 8.341 TFLOP/s, 1 rep) did NOT persist: AO1 re-check, 3 reps each — NN 128.815, NT 123.226, TN 114.927, TT 114.422 TFLOP/s at 16384; NT 12288 143.821, NT 20480 138.321. No cliff at 16384 on re-check; AM1's numbers recorded as a single-rep artifact (cause unknown — no config record survived from AM1; AO1 config: stock ROCm 7.2.4, torch211-venv, nothing else on the card). 6 cells.
- AO2 9070 bf16 rect: grades 2048x512x2048 err 0.024155, 512x2048x512 err 0.018705; timed 8192x2048x8192 104.086, 2048x8192x2048 130.235, 16384x1024x16384 102.727, 1024x16384x1024 58.761 TFLOP/s (3 reps). 6 cells. FLAGGED per S18(a): the skinny 1024x16384x1024 cell deviates ~1.75-2.2x from its siblings on few reps — check-up staged as AP0 (leads this batch); the cell does not count as a finished grade until AP0 resolves.
- AO3 CPU bf16 chunked 16384 NN: 4 row-block chunks 0.42-0.43s each, whole 5.1609 TFLOP/s; grade 4096 err 0.026286. Thread line logged: torch_threads=12 interop=24. S16 audit: MULTICORE (torch thread pool recorded; rate consistent with AN3 multi-thread rates). 2 cells.
- AO4 emu bf16 specials 4096: nan-row nan_out=4096, inf-row nan_out=4096 (inf input row yields NaN via 0*inf products — matches native AN2 exactly), mixed nan_out=4097 inf_out=8189 — emulation propagates specials identically to the native path; no NaN erasure on this track. 3 cells.
- AO5 CPU bf16 long-K: grade 2048x32768x2048 err 0.025222; timed 8192x32768x8192 5.2481, 4096x65536x4096 5.3205 TFLOP/s. Thread line logged (12/24). S16 audit: MULTICORE. 3 cells.
- AO6 9070 bf16 batched: bmm 32x2048 118.579, 64x1024 113.345 TFLOP/s; grade 2048 err 0.025883; NN 8192 stability 10 reps min 117.22 / max 130.22 / mean 121.14. 4 cells.
- BF16 counted total: 122 -> 146.
- AM2 CPU GGUF rotation 8192 (6 cells, GGUF row): q4_0-style rot=False err 3.42296 / rot=True 4.83143; q8_0-style 0.19887 / 2.13327; q4_1-style identical to q4_0 (3.42296 / 4.83143) — rotation as coded hurts every GGUF style at 8192, same direction as plain bf16 (AN5). GGUF block-scaled counted: 41 -> 51 (AM2 6 + AM3 4).
- AM3 emu block-scale specials 4096 (4 cells): block32 err 1.44761, block16 1.23038, per-tensor 3.58968 (finer blocks grade better, per-tensor worst); specials 1024 nan_out=34752 inf_out=0.
- AM4 isolated fp16 8192: 5700 XT WONT rc=-11, iGPU WONT rc=-11 (segfault contained). FP16 counted: 88 -> 90.
- AM5 CPU int64 massive: grade 4096 exact=True; int64 NN 16384 0.0493 TFLOP/s (178.6s, 1 rep); int32 NN 16384 cell still running at batch-23 staging (~15 min, 1 core at 100%). S16 audit: AM5 logged NO thread line — thread behavior UNKNOWN; its timing cells join the owed list for verification on the multi-core build. Not a hostage kill: the lane is progressing (grade + first timed cell logged) and it is the second-to-last queued lane.

Batch 23 lanes (all BF16 focus, pending):
- AP0 S18 check-up: AO2 skinny-rect interleaved A/B 5 reps + neighbor rungs — pending (leads the batch)
- AP1 9070 bf16 death ladder r2 (24576 NT/TN, 32768 NN/NT, 40960 NN attempt) — pending
- AP2 CPU bf16 16384 NT/TN/TT chunked (S16) + NT grade, threads recorded — pending
- AP3 isolated bf16 bmm attempts 5700/iGPU (contained) + emu bf16 rect grades — pending
- AP4 emu bf16 long-K / bmm / 8192 grades — pending
- AP5 9070 bf16 odd sizes 4097/8191/10000 timed + graded — pending
- AP6 CPU bf16 rectangular timed + grade, threads recorded — pending
- Queue reordered per S14: unrun BF16 lanes (AP0-AP6) lead the unrun tail; AM5 running and AM6 (fp32, non-focus) follow undisturbed.

## Batch 24 (lanes AQ0-AQ6, queued 2027-01-02 ~12:12 ET) — BF16 FOCUS BATCH (GRID-RULES S14)

Results recorded from batch 23 lanes AP0-AP6 + AM5/AM6 completions (logs on PC):
- AP0 S18 CHECK-UP #2 VERDICT: CONFIRMED. AO2's skinny-rect effect persists through 5 interleaved reps: 1024x16384x1024 = 57.189/55.820/54.965/55.801/54.996 (mean ~55.8) TFLOP/s vs 16384x1024x16384 = 95.159/90.875/90.151/90.666/89.735 (mean ~91.3), 2048x16384x2048 = 122.936/124.129/124.223/123.339/124.001 (mean ~123.9), 1024x8192x1024 = 62.518/63.611/64.126/62.541/62.907 (mean ~63.1). The K=16384, M=N=1024 skinny shape is genuinely ~2.2x slower than its 2048-wide sibling and ~1.6x slower than its transpose — a real shape effect, promoted to FINDINGS.md. 4 cells.
- AP1 9070 bf16 death ladder r2 (5 cells, NO death yet — 40960 runs): NT 24576 65.449, TN 24576 123.715, NN 32768 47.926, NT 32768 47.114, NN 40960 123.308 TFLOP/s (3 reps each). FLAGGED per S18(a): the 32768 pair (~47) deviates >2x from both neighbors (24576 TN 123.715 and 40960 NN 123.308), and NT 24576 (65.449) deviates ~1.9x from TN 24576 — check-up staged as AQ0 (leads this batch, interleaved 5 reps + 28672 neighbor); the 32768 cells and 24576 NT do not count as finished grades until AQ0 resolves.
- AP2 CPU bf16 16384 orientations chunked: NT 4.5828, TN 5.2551, TT 5.2764 TFLOP/s (4 row-block chunks each); NT grade 4096 err 0.028260. Thread line logged (torch_threads=12 interop=24). S16 audit: MULTICORE. 4 cells.
- AP3 isolated bf16 bmm: 5700 XT WONT rc=-11, iGPU WONT rc=-11 (segfault contained, native WONT on record beside the emu grades); emu rect grades 2048x512x2048 err 0.023556, 512x2048x512 err 0.022643. 4 cells.
- AP4 emu bf16: longK 2048x32768x2048 err 0.022926, bmm slice0 1024 err 0.030262, grade 8192 err 0.026247. 3 cells.
- AP5 9070 bf16 odd sizes: NN 4097 85.992, 8191 123.875, 10000 135.163 TFLOP/s (3 reps); grade 4097 err 0.023129. No odd-size penalty beyond the small-size ramp. 4 cells.
- AP6 CPU bf16 rect: 8192x2048x8192 5.0295, 2048x8192x2048 4.1473, 16384x1024x16384 3.7840 TFLOP/s (1 rep); grade 2048x512x2048 err 0.024505. Thread line logged (12/24). S16 audit: MULTICORE. 4 cells.
- BF16 counted total: 146 -> 174.
- AM5 CPU int64 massive COMPLETE (972.8 s, 3 cells): grade 4096 exact=True; int64 NN 16384 0.0493 TFLOP/s (178.6 s); int32 NN 16384 0.0112 TFLOP/s (787.5 s). S16 audit: NO thread line logged — UNKNOWN; both timing cells stay on the multi-core owed list (int32's 0.0112 TFLOP/s at 787.5 s is consistent with a single core; unproven counts as did-not-run-multicore per the REDO RULE — owed, not dropped).
- AM6 9070 fp32 massive-orient COMPLETE (34.8 s, 4 cells): grade 4096 err 0.000008; NT 16384 0.816, TN 0.832, TT 0.722 TFLOP/s (1 rep each). FLAGGED per S18(a/c): ~0.8 TFLOP/s fp32 at 16384 is far below this card's plain-float comparables on record — single-rep, no config record in the lane; check-up owed in the FP32 block when its turn comes (not staged here — S14 keeps this batch BF16-only). The cells are recorded, not promoted as a finding.

Batch 24 lanes (all BF16 focus, pending):
- AQ0 S18 check-up #3: AP1 death-ladder anomalies interleaved A/B 5 reps + 28672 neighbor — pending (leads the batch)
- AQ1 9070 bf16 death ladder r3 (49152 NN/NT, 57344 NN attempt; death size recorded) — pending
- AQ2 CPU bf16 pre-check probe + bmm timed/graded + 24576 NN row-slice timed, threads recorded — pending
- AQ3 isolated bf16 rect/addmm attempts 5700/iGPU (contained) + emu rect grade — pending
- AQ4 emu bf16 depth r2 (long-K 4096x65536, odd 4097, bmm 64x1024 grades) — pending
- AQ5 9070 bf16 vehicle variants (addmm/baddbmm/linear 8192, _scaled_mm attempt) — pending
- AQ6 9070 bf16 NN ladder fill (12288/20480/24576 timed, 8192 graded) — pending
- Queue reordered per S14: unrun BF16 lanes (AQ0-AQ6) are the whole unrun tail; driver was idle-polling on a drained queue at staging time and picks them up within ~60 s on its own.

## Batch 25 (lanes AR0-AR6, queued 2027-01-02 ~12:20 ET) — BF16 FOCUS BATCH (GRID-RULES S14)

Results recorded from batch 24 lanes AQ0-AQ6 (logs on PC):
- AQ0 S18 CHECK-UP #3 VERDICT — SPLIT: (1) 32768 NN collapse CONFIRMED: 47.413/46.926/46.642/46.587/46.678 TFLOP/s across all 5 interleaved reps vs 28672 NN ~130 and 40960 NN ~103 in the same lane and AP1's blocked 47.926 — the ~2.2-2.8x collapse at exactly 32768 persists through reps and both measurement patterns; promoted to FINDINGS.md. (2) 24576 NT/TN and 32768 NT UNRESOLVED: rep0 (fresh state) NT 24576 = 134.458, TN = 106.019, NT 32768 = 47.252; reps 1-4 collapsed to NT 24576 = 24.734-24.812, TN 24576 = 24.750-24.793, NT 32768 = 8.702-9.797 — stable within reps 1-4 but wildly different from rep0 AND from AP1's blocked-rep values (65.449 / 123.715 / 47.114). The rate depends on measurement pattern/history, not just shape. Per S18 the UNRESOLVED cells stay flagged and are re-queued once more as AR0 (leads this batch) with blocked and interleaved phases separated cleanly in one lane plus config/peak-memory records. 6 cells.
- AQ1 9070 bf16 death ladder r3: DEATH SIZE FOUND for square bf16 GEMM on the 16 GB card — 49152 NN and NT both WONT OutOfMemoryError (a+b+c = 13.53 GiB allocated, tried +4.50 GiB), 57344 NN WONT OOM (+6.12 GiB). Largest running square rung stays 40960 (AP1/AQ0). AR1 bisects 43008/45056/47104 for the exact rung. 0 cells (death attempts recorded as WONTs).
- AQ2 CPU bf16: PRECHECK NN 2048 2.1946 TFLOP/s, threads=12 logged — S16 audit: MULTICORE (thread line on record; rate in family with AP2/AP6). bmm 32x2048 4.8886 TFLOP/s; 24576 NN row-slice 3.4803 TFLOP/s (slice only; whole cell still owed). bmm grade slice0 err 0.057700 FLAGGED per S18(a): ~2x the emu bmm grades on record (AP4 0.030262, AQ4 0.020134) — mini check-up staged as AR6 (native vs emu, 5 slices x 2 seeds). 4 cells.
- AQ3 isolated bf16 rect/addmm: 5700 XT WONT rc=-11 (both shapes), iGPU WONT rc=-11 (both shapes) — native WONTs on record; emu rect grade 2048x512x2048 err 0.024302. 5 cells.
- AQ4 emu bf16 depth r2: longK 4096x65536x4096 err 0.023517, odd 4097 err 0.022958, bmm 64x1024 slice0 err 0.020134. 3 cells.
- AQ5 9070 bf16 vehicles: addmm 8192 120.150 TFLOP/s (3 reps); linear 8192 76.261 TFLOP/s (3 reps — notably below addmm/plain at this size, noted, single-lane so not flagged yet); baddbmm WONT was a HARNESS BUG (bias [8,8192] not broadcastable to [8,8192,8192]) — fixed lane staged as AR2; _scaled_mm bf16 WONT RuntimeError "Invalid scaling configuration — a and b should be float8": _scaled_mm does not accept bf16 inputs on this stack, recorded as a finding-grade WONT. 3 cells.
- AQ6 9070 bf16 NN ladder fill: 12288 144.527, 20480 136.545, 24576 134.159 TFLOP/s (3 blocked reps each — 24576 NN is healthy; the AQ0 anomaly is confined to NT/TN orientations and the interleaved pattern); grade 8192 err 0.027313. 4 cells.
- BF16 counted total: 174 -> 199. Batch 24 total: 25 cells, all lanes rc=0.

Batch 25 lanes (all BF16 focus, pending):
- AR0 S18 check-up #3b: blocked vs interleaved pattern separation (24576 NT/TN, 32768 NN/NT) — pending (leads the batch)
- AR1 9070 bf16 death ladder r4 bisect (43008/45056/47104 NN) — pending
- AR2 9070 bf16 baddbmm fixed + addmm grade 8192 — pending
- AR3 CPU bf16 pre-check + long-K chunked timed/graded, threads recorded — pending
- AR4 isolated bf16 skinny/long-K attempts 5700/iGPU (contained) + emu grades — pending
- AR5 emu bf16 rotation axis + tiny-scale specials — pending
- AR6 S18 mini check-up: CPU bf16 bmm grade native vs emu (AQ2 flag) — pending
- Queue reordered per S14: unrun BF16 lanes (AR0-AR6) are the whole unrun tail; driver was idle-polling on a drained queue at staging time and picks them up within ~60 s on its own.
- S16 audit marks so far: AP2 MULTICORE, AP6 MULTICORE, AQ2 MULTICORE, AM5 UNKNOWN (int64/int32 timing cells owed a multi-core rerun). Multi-core build + AJ6 16384 / AL6 8192 owed cells still wait for the FP16 block per S14.

## Batch 26 (lanes AS0-AS6, queued 2027-01-02 ~12:50 ET) — BF16 FOCUS BATCH (GRID-RULES S14)

Results recorded from batch 25 lanes AR0-AR6 (logs on PC):
- AR0 S18 CHECK-UP #3b VERDICT — pattern separated, both halves resolved: (1) Pattern A (blocked, alloc once, no empty_cache between reps): NT 24576 stable 133.897-134.313, NN 32768 stable 47.081-47.468, NT 32768 stable 47.053-47.282 — all healthy-or-intrinsic, no collapse beyond the known 32768 rate. TN 24576 ran 106.597/106.991/107.535 then transitioned to 134.702/134.509 at reps 3-4 (kernel-selection transition; follow-up staged as AS2, 10 reps). (2) Pattern B (interleaved, fresh alloc + empty_cache per rep, shapes cycled): rep0 healthy (NT 24576 118.684, TN 133.732, NT 32768 50.124), reps 1-4 collapsed NT 24576 to 24.732-24.787, TN 24576 to 24.732-24.817, NT 32768 to 8.702-9.809, while NN 32768 held 46.316-46.519. VERDICTS: the 24576 NT/TN collapse and the extra 32768 NT collapse under interleaving are ARTIFACTS of the interleaved measurement pattern (fresh-alloc/empty_cache cycling), not device rates — blocked reps are stable. The 32768 NN+NT rate of ~47 TFLOP/s in BOTH patterns is CONFIRMED intrinsic (extends the AQ0 FINDINGS entry from NN to NT). Peak memory recorded: 24576 = 6.78 GiB, 32768 NN = 10.03 GiB, NT = 12.03 GiB. 8 cells.
- AR1 death ladder r4: 43008 NN RUNS 131.441, 45056 NN RUNS 135.379, 47104 NN WONT OutOfMemoryError (tried +4.13 GiB, 12.43 GiB allocated, 3.19 GiB free). Death rung for square bf16 NN is now between 45056 and 47104; AS1 bisects 46080 and tries 47104 NT. 2 cells.
- AR2 vehicles r2: baddbmm FIXED runs 115.097 TFLOP/s (the AQ5 WONT was the harness bias-shape bug, closed); addmm grade 8192 err 0.030475, in family with the other bf16 grades. 2 cells.
- AR3 CPU bf16: PRECHECK 2.1558 TFLOP/s threads=12 — S16 audit: MULTICORE. Long-K 4096x65536x4096 chunked total 5.2678 TFLOP/s (8 chunks 5.1258-5.3850, consistent); long-K grade err 0.022295. 3 cells.
- AR4 isolated skinny/long-K: 5700 XT WONT rc=-11 x2, iGPU WONT rc=-11 x2 (native WONTs on record); emu grades 1024x16384x1024 err 0.020215, 2048x32768x2048 err 0.021385. 6 cells.
- AR5 emu rotation: norot grade 4096 err 0.028891; rot(signflip) grade err 12.421753 FLAGGED per S18 — on inspection the AR5 lane itself divided b by s as a row vector (scaling b's columns) while a was column-scaled, so the rotated product cannot equal the reference by construction: suspected HARNESS BUG, not a format result. Check-up staged as AS0 (leads this batch): corrected rotation (b rows scaled) vs norot vs the buggy variant reproduced, interleaved, same seeds. Tiny-scale grade read rel-err 0.000000 — degenerate clamped metric at 1e-30 inputs; AS0 re-grades it with an RMS-normalized error. 3 cells (norot stands; rot + tiny-scale flagged pending AS0).
- AR6 S18 mini check-up VERDICT — ARTIFACT: AQ2's flagged CPU bmm slice0 err 0.057700 reproduced EXACTLY (seed331 slice0 native 0.057700) with the emu track at 0.057323 on identical inputs; all 10 slice/seed pairs agree native-vs-emu within 0.0004 (range 0.019207-0.057700). There is no native-path effect: slice0 of seed331 is simply a high-error input slice on both tracks. Flag closed as ARTIFACT (input-slice variance). 2 cells.
- BF16 counted total: 199 -> 225. Batch 25 total: 26 cells, all lanes rc=0.
- S16 audit marks added: AR3 MULTICORE (thread line + rate). CPU bf16 24576 whole cell remains OWED (projected ~100 min at ~5.3 TFLOP/s even chunked; reruns on the multi-core build per S16, not dropped). Multi-core build + AJ6 16384 / AL6 8192 owed cells still wait for the FP16 block per S14.

Batch 26 lanes (all BF16 focus, pending):
- AS0 S18 check-up: emu rot corrected vs norot vs buggy repro + tiny-scale RMS — pending (leads the batch)
- AS1 9070 bf16 death ladder r5 (46080 NN bisect, 47104 NT) — pending
- AS2 9070 bf16 TN 24576 10-rep transition check + NT control — pending
- AS3 CPU bf16 pre-check + 12288 NN chunked timed + grade — pending
- AS4 isolated bf16 bmm/addmm attempts 5700/iGPU (contained) + emu grades — pending
- AS5 emu bf16 specials NaN/Inf/zero + scale axis grades — pending
- AS6 9070 bf16 orientation ladder NT/TN/TT 16384/20480 + TT grade — pending
- Queue reordered per S14: unrun BF16 lanes (AS0-AS6) are the whole unrun tail; driver was idle-polling on a drained queue at staging time and picks them up within ~60 s on its own.

## Batch 27 (lanes AT0-AT6, queued 2027-01-02 ~12:55 ET) — BF16 FOCUS BATCH (GRID-RULES S14)

Results recorded from batch 26 lanes AS0-AS6 (logs on PC):
- AS0 S18 CHECK-UP VERDICT — ARTIFACT (harness bug, confirmed): corrected rotation (b rows scaled) grades IDENTICALLY to norot on both seeds (rel 0.028891 / 0.028421, RMS 0.002350 / 0.002349), and the AR5 buggy variant reproduced in isolation gives rel 12.421753 / RMS 1.414505, exactly AR5's flagged number. AR5's rot result was the lane's own row/column scaling bug; bf16 rotation by sign-flip costs nothing on the emu track. Tiny-scale re-grade with RMS metric: 0.002349 — normal bf16 error; the clamped rel-err 0.000000 was a degenerate metric, closed. 4 cells.
- AS1 death r5: 46080 NN WONT OutOfMemoryError (tried +3.96 GiB, 11.90 GiB allocated) — NN death interval narrows to 45056 (runs) / 46080 (OOM). The 47104 NT attempt in the same lane is TAINTED: it started with 11.90 GiB still allocated (the WONT path did not free the failed attempt's tensors), so it is NOT a clean rung; clean re-attempt staged as AT0 (fresh process order: NT first, exception-safe frees). 0 cells.
- AS2 TN/NT transition: TN 24576 blocked reps 0-4 at 134.063-134.362, dip rep5 125.160 / rep6 108.168, back to ~134.1 reps 7-9. NT 24576 reps 0-2 at 106.816-109.399, then transitions UP to 133.779-134.095 from rep3 onward, stable. Combined with AR0 (TN 107->134 at reps 3-4), the 24576 NT/TN rate is BISTABLE between ~107 and ~134 TFLOP/s, switching between reps within a single allocation — promoted to FINDINGS.md. AT1 maps the neighbor sizes 20480/26624 per-rep. 2 cells.
- AS3 CPU bf16: PRECHECK 2.3456 TFLOP/s threads=12 — S16 audit: MULTICORE (note: single-rep 2048 timing is coarse, ~0.01 s). 12288 NN chunked whole cell: total 3.7057 TFLOP/s (6 chunks, rates rising 3.1891 -> 4.7389 across chunks); grade 4096 err 0.033211. CORRECTION to the batch-25 note: at this measured rate the CPU 24576 whole cell is seconds-to-minutes, not ~100 min — the earlier projection was a misestimate; AT2 runs the 24576 and 32768 whole cells chunked and closes the owed cells. 3 cells.
- AS4 isolated: 5700 XT WONT rc=-11 (bmm, addmm), iGPU WONT rc=-11 (bmm, addmm); emu bmm grade 0.023331, addmm grade 0.027347. 6 cells.
- AS5 emu specials: NaN propagates fully on the emu track (refNaN=2048, emuNaN=2048 — no NaN erasure in this bf16-cast path); Inf propagates (1024=1024, no spurious NaN); zero inputs give exactly zero output; scale axis: 1e2 rel 0.029209 / RMS 0.002345, 1e-2 rel 0.020853 / RMS 0.002346 — RMS error is scale-invariant, rel-err wobbles with the clamp. 5 cells.
- AS6 orientation ladder: 16384 NT 119.786 / TN 118.711 / TT 115.970; 20480 NT 136.793 / TN 136.802 / TT 137.079 (all blocked 5-rep means); TT grade 4096 err 0.025609. 7 cells.
- BF16 counted total: 225 -> 252. Batch 26 total: 27 cells, all lanes rc=0.

Batch 27 lanes (all BF16 focus, pending):
- AT0 9070 bf16 death r6 clean (47104 NT fresh, 45568 NN bisect) — pending
- AT1 9070 bf16 NT bistability map 20480/26624 per-rep — pending
- AT2 CPU bf16 24576/32768 whole cells chunked (owed closed) — pending
- AT3 9070 bf16 grade ladder 12288/16384 — pending
- AT4 isolated bf16 linear/_scaled_mm attempts 5700/iGPU + emu grade — pending
- AT5 emu bf16 depth r3 (bmm128, rect, K-split order) — pending
- AT6 9070 bf16 skinny/tall timed + grade — pending
- Queue reordered per S14: unrun BF16 lanes (AT0-AT6) are the whole unrun tail; driver idle-polling picks them up within ~60 s.

## Batch 28 (lanes AU0-AU6, queued 2027-01-02 ~13:20 ET) — BF16 FOCUS BATCH (GRID-RULES S14)

Results recorded from batch 27 lanes AT0-AT6 (logs on PC):
- AT0 death r6: NT 47104 clean-process attempt WONT OutOfMemoryError (started 15.86 GiB free; +4.13 GiB alloc failed with 12.40 GiB allocated — the harness holds a, b AND their contiguous transposes, so NT death at 47104 is recorded under that memory pattern). NN 45568 attempt TAINTED AGAIN: it started with only 7.44 GiB free because AT0's finally deleted a,b but not the aa/bb contiguous copies (12.13 GiB still allocated) — not a clean rung. AU1 reruns NN 45568 first in a fresh process with full deletes, and NT 47104 with transpose VIEWS (no contiguous copies). 0 cells.
- AT1 bistability map: NT 20480 stable 136.7-137.5 across 10 reps (rep0 140.432); NT 26624 stable 136.3-138.1 EXCEPT rep7 = 38.121 TFLOP/s, a single-rep ~3.6x collapse. S18 FLAG: single rep + >2x deviation from neighbors — check-up staged as AU0 (20 reps + interleaved 24576 NT control + config). The 24576 two-state bistability (~107/~134) does NOT extend to 20480 or 26624 baselines (~137). 2 cells.
- AT2 CPU bf16: PRECHECK 2.4222 TFLOP/s threads=12 — S16 audit: MULTICORE. 24576 NN chunked whole cell 3.5206 TFLOP/s (12 chunks, 8.4 s total); 32768 NN chunked whole cell 5.1595 TFLOP/s (16 chunks, 13.6 s) — the owed CPU massive whole cells are CLOSED, both multicore-proven. Note 32768 runs FASTER per flop than 24576 on CPU (5.16 vs 3.52), opposite of the GPU pattern. 3 cells.
- AT3 9070 grades: NN 12288 err 0.029802; NN 16384 err 0.026379. 2 cells.
- AT4 isolated: 5700 XT WONT rc=-11 (linear, _scaled_mm), iGPU WONT rc=-11 (linear, _scaled_mm); emu linear grade 0.023646. 5 cells.
- AT5 emu depth r3: bmm128 slice0 grade 0.027037; rect 8192x1024x2048 grade 0.023633; rect 2048x1024x8192 grade 0.025179; K-split accumulation order: singlepass == ksplit4 exactly (0.021065 both) — no accumulation-order effect on the fp32-accum emu track at this shape. 4 cells.
- AT6 skinny/tall: 1024x16384x1024 58.984 TF; 16384x1024x16384 107.490 TF; 4096x32768x4096 107.725 TF; 8192x1024x8192 98.816 TF (all blocked 5-rep means); skinny grade 0.022390. 5 cells.
- BF16 counted total: 252 -> 273. Batch 27 total: 21 cells, all lanes rc=0.
- S16 audit marks added this tick: AT2 MULTICORE (pre-check thread line on record); AS3/AR3 MULTICORE (prior ticks). Remaining un-audited CPU lanes continue next ticks.

Batch 28 lanes (all BF16 focus, pending):
- AU0 S18 CHECK-UP: 26624 NT dip re-check (20 reps + 24576 control) — pending, LEADS the batch per S18
- AU1 9070 bf16 death r7 truly clean (NN 45568 fresh + NT-view 47104) — pending
- AU2 CPU bf16 NT 12288 chunked + NT grade (pre-check first) — pending
- AU3 9070 bf16 orientation grades NT/TN 8192 + TT 12288 — pending
- AU4 isolated bf16 einsum/SDPA attempts 5700/iGPU + emu SDPA grade — pending
- AU5 emu bf16 depth r4 (rot8192, tiny inputs, mixed specials) — pending
- AU6 9070 bf16 NN ladder fill 28672/30720 + TN 32768 — pending
- Queue reordered per S14: unrun BF16 lanes (AU0-AU6) are the whole unrun tail; driver idle-polling picks them up within ~60 s.

## Batch 29 (lanes AV0-AV3, queued 2027-01-02 ~13:22 ET) — BF16 FOCUS BATCH (GRID-RULES S14)

Interim results from batch 28 (AU3-AU6 still running at staging time; their results land next tick):
- AU0 FAILED rc=1 in 0.8 s, 0 cells — HARNESS BUG, no result: torch.cuda.clock_rate() exists as an attribute but raises ModuleNotFoundError (amdsmi not installed) when called, and the call sat in the config print before the try block. The S18 dip check-up is still OWED; fixed retry staged as AV0 (sclk read via rocm-smi, call inside try). The 26624 NT dip stays FLAGGED, unresolved.
- AU1 death r7: NN 45568 RUNS CLEAN 112.728 TFLOP/s (started 15.86 GiB free) — NN death interval narrows to 45568 (runs) / 46080 (OOM); final bisect 45824 staged as AV1. NT 47104 with transpose VIEWS (no contiguous copies) still WONT OutOfMemoryError (a+b+output alone is 12.4 GiB at this size) — NT death at 47104 confirmed under both memory patterns. 1 cell.
- AU2 CPU bf16 NT: PRECHECK 2.0636 TFLOP/s threads=12 — S16 audit: MULTICORE. NT 12288 chunked whole cell 4.4284 TFLOP/s (6 chunks); NT grade 4096 err 0.027834. CPU orientation rates at 12288: NT 4.43 > NN 3.71 (AS3). 3 cells.
- BF16 counted total: 273 -> 277 (AU1+AU2 only; AU3-AU6 pending at staging).

Batch 29 lanes (all BF16 focus, pending):
- AV0 S18 dip check-up RETRY (rocm-smi sclk) — pending, leads this batch
- AV1 9070 bf16 death r8 NN 45824 final bisect — pending
- AV2 CPU bf16 TN 12288 chunked + TN grade (pre-check first) — pending
- AV3 9070 bf16 NN grade 20480 — pending
- Queue order per S14: AU3-AU6 (already queued BF16) run first, then AV0-AV3; all unrun lanes are BF16.
