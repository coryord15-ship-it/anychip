# AnyChip Full-Grid Matrix

State per question family x format group x processor. States: graded result /
WONT + error / EMULATED + grade / NO PATH / pending. Updated with every batch.
Run: feat/full-grid-run-20270102, stock ROCm 7.2.4. AI-assisted (Muse).

Legend: processors 9070 = RX 9070 XT (16 GB), 5700 = RX 5700 XT (8 GB),
iGPU = 9900X3D integrated (shared RAM), CPU = 9900X3D (system RAM).

## RX 9070 XT

| Family | Plain floats (fp64/32/16, bf16, tf32) | FP8 (e4m3/e5m2) | Integers (int64/32/16/8, uint8) | Block-scaled (MX/NV) | Odd splits / sub-4 |
|---|---|---|---|---|---|
| Attempt census | graded (lanes J, N) | graded (lanes J, N) | graded (lanes J, M, W) | graded: native WONTs recorded + GPU emu deep (lane AA1, 24 cells) | GPU emu deep pending (lanes AB2, AB6) |
| Orientation NN/NT/TN/TT | graded 1024 + 4096 (lanes N, Y) | graded (lane N); 8192 orientations pending (lane AB4) | partial (lane W) | pending | n/a |
| Size ladder / massive | 4096 timed (lane R); massive graded (lane Z1, 11 cells, death sizes recorded) | 4096 timed (lane R); deep graded (lane Z5, 10 cells); 12288 attempt pending (lane AB4) | 1024/2048 (lane W) | timed 2048/4096 emu (lane AA1) | pending |
| Timing depth (reps) | graded (lanes R, Y) | graded (lane R) | graded (lane W) | graded emu (lane AA1) | pending (lane AB6) |
| Error grade vs layer-0 | proxy graded (lane R) | proxy graded (lane R); deep grade (lane Z5) | pending | EMULATED graded (lanes T, AA1) | EMULATED (lanes V, Z6); GPU track pending (lane AB6) |
| Float specials | graded (lane Q) | graded (lane Q) | n/a | pending | pending |
| Rotation axis (<=4 bit + FP8) | n/a | e4m3 graded (lane Z5); e5m2 pending (lane AB4) | pending (lane Z6) | 4-bit graded (lane AA1) | pending (lanes Z6, AB6) |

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
| Attempt census | graded (lanes H, O, U) | WONT no dtype -> emulation | graded attempts (lane O); deep pending (lane AB3) | EMULATED deep graded with rotation (lane AA4, 24 cells) | EMULATED (lanes V, Z6) |
| Size ladder / massive | 4096 graded (lanes S, U); 8192 graded (lane Z2, 8 cells, 5613.6 s) | emu deep pending (lane AB5) | 4096 attempts pending (lane AB3) | graded (lane AA4) | pending |
| Layer-0 anchors | FP128/FP80 graded (lanes I-tails, AA6: 3 cells) | n/a | n/a | n/a | n/a |

## GGUF storage types (CPU emulation vehicle)

| Family | Types | State |
|---|---|---|
| Vehicle v1 graded 1024 | q4_0 q4_1 q5_0 q5_1 q8_0 q8_1 q2_k q3_k q4_k q5_k q6_k iq4_nl | graded (lane AA5, 15 cells incl 2048 timing for q4_0/q8_0/q4_k); 2048 graded pending (lane AB1) |
| Vehicle v2 graded 1024 | iq1_s iq1_m iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq4_xs tq1_0 tq2_0 | pending (lane AB1) |

Cells done (state.json): 413 at 2027-01-02T11:45Z. Batch 7 complete: Z1 11, Z2 8, Z3 0, Z4 0, Z5 10, Z6 16 cells.
Batch 8 complete 2027-01-02T11:45Z: AA1 24, AA2 0, AA3 0, AA4 24, AA5 15, AA6 3 cells. Driver exited on drain (pre-upgrade driver); relaunched 11:43Z to run AA lanes, drained again 11:45Z.
Batch 9 (lanes AB1-AB6) queued 2027-01-02 ~06:50 ET: AB1 GGUF vehicle v2 (10 remaining types graded 1024) + v1 types graded at 2048, AB2 odd-split GPU emulation deep on 9070, AB3 CPU integer deep to 4096, AB4 9070 FP8 orientations at 8192 + 12288 massive + e5m2 rotation, AB5 CPU FP8 emulation deep to 8192, AB6 sub-4 GPU emulation deep on 9070 with rotation. Batch 9 also upgrades the driver to the idle-poll version (watches queue.json, self-starts staged lanes).
