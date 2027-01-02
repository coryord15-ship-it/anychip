# AnyChip wave 4 — #16 Lock Audit (Dec 31, 2026)

**Verdict: RAN — the box's capability locks are now inventoried in one place: what each device can actually do, through which path, and which numbers are still locked behind Cory's emulated-paths rule.** Raw: PC ~/wave4-results-g4/results.jsonl (inventory job 20261231-150352) + the wave-4 raw files it indexes. Fix state verified in-job: power/control = **on** on all 10 AMD PCI functions (both 5700 XT functions 07:00.0/.1 included). **Update (Dec 31, follow-through): the 5700 bandwidth/allocation ceilings are no longer locked — rerun under the rule, see the table below.** ROCm 7.2.4, runtime 1.18. VRAM at audit time: baseline everywhere (166,440,960 B used on GPU0 — no leaked allocations from wave 4).

## RX 9070 XT (gfx1201) — no path restriction
| Capability | State | Evidence |
|---|---|---|
| hipBLASLt GEMM, all dtypes/layouts | Unlocked, pick has known defects | #34/#37/#38/#45/#46/#48 (waves 2–4) |
| FP8 matrix path | Unlocked, 202–251 TF square, <bf16 at long-K | #8/#43 |
| Bandwidth | 563–630 GB/s by pattern (88–98% of spec) | #28 |
| Allocation | 15.75 GiB single alloc of 15.92 | #14 |
| Serving (llama.cpp HIP) | Works ONLY with ROCR_VISIBLE_DEVICES=0 (3-GPU enumeration segfaults) | S1/S1b jobs |
| Bad-pick workaround (patched Tensile tables) | Present on box: ~/hipblaslt-gfx1201-patched (134 MB), validated in the #18474 work (reply held by Cory) | Dec 31 AM jobs |

## RX 5700 XT (gfx1010) — EMULATED PATHS ONLY (Cory's rule, Dec 31, 2026)
Emulated-path work: https://github.com/coryord15-ship-it/rx5700xt-rocm
| Capability | State | Evidence |
|---|---|---|
| Stock hipBLASLt | **Absent** — stock library dir carries no gfx1010 tables (G4 listing: hipblaslt library = gfx1201 only) | #39/#43 + G4 |
| Stock rocBLAS | **Absent for gfx1010** — stock library listing shows Kernels.so for gfx908/90a/942/950/1030/1100–1151/1200/1201, none for gfx1010 | G4 listing |
| Stock torch matmul | Segfaults (−11) in the 2.11 venv | #43, G2 |
| Minimal hipBLASLt seed install | **Present on box:** ~/hipblaslt-gfx1010-install — the sanctioned route; FP32 NT only, one generic kernel (0.73 TF, #43) | G4 assets |
| Published rocBLAS (ours) | **Present:** ~/stage5-fp16-out2/library/gfx1010 (Kernels.so-000-gfx1010.hsaco) | G4 assets |
| BF16 shim / INT4 / FP8 emulation / INT8 weight path | The sanctioned emulated routes per the rule; wave 4 ran NO new 5700 measurements through them (its stock-route legs were quarantined instead — see below) | rule section, WAVE4-LOG |
| Bandwidth / allocation ceilings | **Measured under the rule** (Dec 31 rerun, job 20261231-151821-wave4-rerun5700, our stack live in-process, rocBLAS handle created on the 5700 first): copy 400.5 GB/s (89.4% of 448 spec), write 433.8 GB/s (96.8%); largest single alloc 7.50 GiB of 7.98 GiB (94.0%). Wave 4's stock-route numbers (copy 400.1 GB/s; 7.75 GiB) superseded, kept in the #28/#14 files | #28/#14 rerun |

## iGPU (gfx1036)
GTT-backed (15.21 GiB carve of system RAM), 67.9 GB/s copy — usable as spill, not as a compute peer. Torch enumerates it inconsistently (appears as a CPU-class agent in the 2.11 venv's device list).

## The audit's point
Every "lock" on this box is now one of three kinds, and they're not the same problem: (1) missing vendor support (gfx1010 BLAS — worked around by our emulated paths, never by stock), (2) pick-quality defects on a supported card (9070 — measured exhaustively, workaround tables on the box), (3) enumeration fragility (3-GPU segfault — one env var). Nothing on the list is a silent lock: each has a named state and a named route around it or a named reason there isn't one.
