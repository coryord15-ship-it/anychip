# AnyChip Full-Grid Matrix

State per question family x format group x processor. States: graded result /
WONT + error / EMULATED + grade / NO PATH / pending. Updated with every batch.
Run: feat/full-grid-run-20270102, stock ROCm 7.2.4. AI-assisted (Muse).

Legend: processors 9070 = RX 9070 XT (16 GB), 5700 = RX 5700 XT (8 GB),
iGPU = 9900X3D integrated (shared RAM), CPU = 9900X3D (system RAM).

## RX 9070 XT

| Family | Plain floats (fp64/32/16, bf16, tf32) | FP8 (e4m3/e5m2) | Integers (int64/32/16/8, uint8) | Block-scaled (MX/NV) | Odd splits / sub-4 |
|---|---|---|---|---|---|
| Attempt census | graded (lanes J, N) | graded (lanes J, N) | graded (lanes J, M, W) | native attempts + GPU emu deep pending (lane AA1) | pending |
| Orientation NN/NT/TN/TT | graded 1024 + 4096 (lanes N, Y) | graded (lane N) | partial (lane W) | pending | n/a |
| Size ladder / massive | 4096 timed (lane R); massive graded (lane Z1, 11 cells, death sizes recorded) | 4096 timed (lane R); deep pending (lane Z5) | 1024/2048 (lane W) | pending | pending |
| Timing depth (reps) | graded (lanes R, Y) | graded (lane R) | graded (lane W) | pending | pending |
| Error grade vs layer-0 | proxy graded (lane R) | proxy graded (lane R); deep grade pending (lane Z5) | pending | EMULATED (lane T) | EMULATED (lanes V, Z6) |
| Float specials | graded (lane Q) | graded (lane Q) | n/a | pending | pending |
| Rotation axis (<=4 bit + FP8) | n/a | pending (lane Z5) | pending (lane Z6) | pending | pending (lane Z6) |

## RX 5700 XT

| Family | Plain floats | FP8 | Integers | Block-scaled | Odd splits / sub-4 |
|---|---|---|---|---|---|
| Attempt census | WONT: torch segfault rc=139 (lanes I, K, X1) | WONT: segfault rc=139 (lanes I, K, X1) | WONT: segfault rc=139 (lanes I, K, X1) | isolated attempts pending (lane AA2) | pending attempt |
| Massive ladder | pending isolated 4096-8192 (lane Z3) | pending (lane Z3) | pending (lane Z3) | pending | pending |
| Emulation track | EMULATED graded vs fp64 (lane P) | EMULATED graded (lane P) | EMULATED graded (lane P) | EMULATED (lane T) | EMULATED (lanes V, Z6) |

## iGPU

| Family | Plain floats | FP8 | Integers | Block-scaled | Odd splits / sub-4 |
|---|---|---|---|---|---|
| Attempt census | WONT: segfault rc=139 (lanes G2, L, X2) | WONT: segfault rc=139 (lanes L, X2) | WONT: segfault rc=139 (lanes L, X2) | isolated attempts pending (lane AA3) | pending attempt |
| Massive ladder | pending isolated 4096/8192 (lane Z4) | pending (lane Z4) | pending (lane Z4) | pending | pending |
| Emulation track | EMULATED graded vs fp64 (lane P) | EMULATED graded (lane P) | EMULATED graded (lane P) | EMULATED (lane T) | EMULATED (lanes V, Z6) |

## CPU (9900X3D)

| Family | Plain floats | FP8 | Integers | Block-scaled | Odd splits / sub-4 |
|---|---|---|---|---|---|
| Attempt census | graded (lanes H, O, U) | WONT no dtype -> emulation | graded attempts (lane O) | EMULATED (lane T) | EMULATED (lanes V, Z6) |
| Size ladder / massive | 4096 graded (lanes S, U); 8192 pending (lane Z2) | n/a | pending | pending | pending |
| Layer-0 anchors | FP128/FP80 graded (lane I-tails) | n/a | n/a | n/a | n/a |

Cells done (state.json): 313 at 2027-01-02T10:12Z. Batch 7: Z1 done (11 cells), Z2 running, Z3-Z6 queued.
Batch 8 (lanes AA1-AA6) queued 2027-01-02 ~05:20 ET: AA1 9070 block-scaled native attempts + GPU emulation deep (rotation for 4-bit), AA2 5700 isolated block-scale attempts, AA3 iGPU isolated block-scale attempts, AA4 CPU block-scale emulation deep with rotation, AA5 GGUF storage-type vehicle v1 (12 types graded, 3 timed), AA6 CPU FP80/FP128 deep.
