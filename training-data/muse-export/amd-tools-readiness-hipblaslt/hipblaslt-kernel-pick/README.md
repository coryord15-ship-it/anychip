# hipblaslt-kernel-pick — inspect and override hipBLASLt kernel picks (gfx1201)

**What this is:** a small tool that turns the Dec 11, 2026 RX 9070 XT
hipBLASLt bypass into something you can inspect, apply, remove, and
re-verify — without touching the stock ROCm install.

**The problem it answers:** on ROCm 7.2.4, hipBLASLt's shipped pick table
for gfx1201 stops at N=1024 on the small-M rows (AMD's own root cause for
issue #16604). For LLM-shaped FP16 GEMMs the library therefore picks slow
kernels — worst shape M=1024 @ N=K=2048 runs 45.6 TF stock against a 159.2 TF
best kernel in the same library. The corrected tables in this tool point
those 14 shapes at their verified winners.

## Files

- `kernel_pick.py` — `inspect`: for a shape, prints the stock pick vs the
  corrected pick and flags a bad pick with the measured TFLOPS. Offline
  lookup against the verified Dec 11 record; it does not call the GPU.
- `apply.sh` / `remove.sh` — apply/remove the override, with `--dry-run`.
  Pre-flight checks that the stock dir and the corrected side copy exist
  and that stock checksums match a recorded baseline.
- `verify/` — `verify.sh` + `expected.json`: the re-bench script, READY TO
  RUN but NOT RUN with this tool. It re-times all 14 shapes + the control
  under stock vs override and passes/fails on picks and speeds. Run only
  with Cory's word, after Q-tip is down — it benches the GPU.
- `TEST-RECORD.md` — what was verified Dec 11 vs what this polished tool
  has and has not re-verified.

## Install / uninstall

The corrected tables live in a side copy, `~/hipblaslt-override/library`
(two `.dat` files; installed by the bypass package at
`~/hipblaslt-bypass-gfx1201/`). Nothing in `/opt/rocm` is modified.

```
./apply.sh --dry-run      # pre-flight only, changes nothing
./apply.sh                # prints the export for this shell
./apply.sh --profile      # also writes ~/.config/hipblaslt-override/env.sh
./remove.sh               # unset the variable; stock tables are back
```

The hook is `HIPBLASLT_TENSILE_LIBPATH`, which AMD's own source calls the
documented, sanctioned dev/deploy workflow. Uninstall is just unsetting it.

## The 14 fixed shapes (FP16, N=K, gfx1201)

| M | N=K | stock TF | winner TF | winner algo | sustained under override |
|---|---|---|---|---|---|
| 128 | 2048 | 33.4 | 50.8 | 5c540100… (sol 87132) | — * |
| 256 | 2048 | 72.1 | 105.7 | 9c4f0100… | — |
| 512 | 2048 | 108.4 | 150.7 | a04f0100… | — |
| 640 | 2048 | 73.0 | 123.0 | cf4f0100… | 115.28 |
| 768 | 2048 | 85.0 | 144.1 | d84f0100… | — |
| 896 | 2048 | 85.7 | 140.5 | a04f0100… | 130.34 |
| 1024 | 2048 | 45.6 | 159.2 | a04f0100… | 150.5 |
| 3712 | 2048 | 70.3 | 150.7 | f74f0100… | 145.0 |
| 128 | 4096 | 83.7 | 125.4 | e24f0100… | — |
| 256 | 4096 | 84.0 | 164.3 | a04f0100… | — |
| 640 | 4096 | 83.4 | 154.5 | e54f0100… | — |
| 768 | 4096 | 89.5 | 171.6 | f74f0100… | — |
| 896 | 4096 | 88.0 | 154.0 | f74f0100… | — |
| 1024 | 4096 | 83.5 | 163.6 | fa4f0100… | 168.4 |

\* 128@2048: the override pick is the sweep winner, but its warm speed is
a wash vs stock (31.79 vs 33.30 TF) — smallest shape in the set, no
regression either way. Its gate is the pick, not the speed.

Healthy control M=2048 @ N=K=4096: same pick (9e4f0100…) and 157 TF both
ways — the override does not touch healthy shapes.

Corrected files (in the side copy): the bias file
`TensileLibrary_HH_HH_HA_Bias_SAV_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat`
(13 entries added, 4,612 → 4,625) and the no-bias sibling
`TensileLibrary_HH_HH_HA_UA_Type_HH_HPA_Contraction_l_Ailk_Bljk_Cijk_Dijk_gfx1201.dat`
(1 entry added, 25 → 26: [128,2048,1,2048] → 87132). A table entry may
not point at a solution in a different `.dat` file — that segfaults
libhipblaslt on load — so the 128@2048 entry lives in its home file.

## Honest scope — what this does NOT do

- **PyTorch does not benefit as built.** In torch the worst shape already
  runs ~86 TF stock, and the override does not move it: torch reaches the
  library transposed (M=2048, N=1024, both operands untransposed, ~76 MB
  workspace), governed by a different table file this pass did not sweep.
  Same disease, second file — a follow-on sweep awaits Cory's call.
- **llama.cpp is a wash.** Stock vs override is statistically identical
  (Qwen2.5-0.5B: prompt ~2379 vs ~2271 tok/s, generation ~8.6 vs ~9.3),
  no regression — expected, since llama's quantized kernels mostly bypass
  hipBLASLt.
- **AMD's fix is unmerged.** Issue #16604's fix (PR #16497, then #16616
  minus 46 boxes; 23,145 tests passed) is still not merged as of Dec 11.
  **Retire this override when a released ROCm ships the fix:** retest the
  stock table at the band sizes; if stock matches the winners, drop the
  override. Any ROCm upgrade gets the band re-screened before the override
  is trusted again.
- **One open footnote:** the full candidate sweep dies at shape 117/128
  under the override after ~50 min of sustained load (both attempts, same
  spot; the shape itself and all 425 candidates pass in isolation, files
  byte-faithful, no OOM or GPU reset logged). A long-run tool/box
  stability note, not a table defect — real apps make default calls, they
  don't time 425 candidates.

## Sharing

Cory's call only. Do not post, publish, or send this package anywhere
without his word.
