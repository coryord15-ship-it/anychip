# Extension E6: IQ3_XXS at 32K on Vulkan -- the shootout's niche, tested

**Date:** Nov 29, 2026, ~4:51 AM EST (overnight chain, extension link E6)
**Question:** the format shootout's one IQ3_XXS win was VRAM
headroom (~1.6 GB lower bench peak). The depth link found the
UD-Q3_K_XL **spilling at 32K on Vulkan** (killed and marked)
while the Lemonade ROCm build fit cleanly at 86.54 tg128.
Does the smaller IQ3 file fit at 32K on Vulkan where the Q3
could not -- i.e. is IQ3_XXS the 32K-on-Vulkan fallback?

## Verdict

**No. IQ3_XXS spills at 32K on Vulkan too -- peak shared
1,210.8 MB, over the same 1,000 MB line the Q3 was marked
at (its peak was 1,158 MB).** The bench was killed on the
crossing and **no tg128 number is claimed**. The headroom
niche is refuted at 32K on this engine: the ~1.6 GB the
IQ3 saves on weights does not decide the fit at this depth
-- the 32K q8_0 KV allocation and Vulkan-side buffers push
both UD quants over the same edge. The only measured 32K
fit on this box remains the Lemonade ROCm build
(86.54 tg128, depth link).

## Protocol

Identical fresh-process protocol to the depth link's
Protocol A spill arms:

- Binary: official Vulkan b12843 `llama-bench.exe`
  (`D:\YourProject\moe-arm2\vulkan-official\b12843\`)
- Model: `D:\YourProject\moe-arm2\formats\Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf`
  (12,848,766,112 bytes, verified on disk at job start)
- Command: `llama-bench -m <IQ3> -ngl 99 -fa 1 -ctk q8_0
  -ctv q8_0 -p 512 -n 128 -d 32768 -r 3 -o json`
  (pp512 row included alongside tg128; neither row
  completed -- see below)
- Clean-machine gate before the run: **PASS** -- RAM free
  21.68 GB, GPU 589.3 MB dedicated / 137.4 MB shared
  (tonight's idle baseline), no llama processes, LM Studio
  empty.
- Dedicated + shared GPU memory sampled every ~3 s
  throughout; spill line 1,000 MB shared (the depth link's
  line); crossing = kill + mark, no number claimed.

## Result: SPILL-ABORTED

| Measure | Value |
|---|---|
| Outcome | **spill-abort, killed at the 1,000 MB shared crossing** |
| Wall time to abort | 35.8 s |
| Peak dedicated GPU | 14,885.7 MB |
| Peak shared GPU | **1,210.8 MB** (line: 1,000 MB) |
| tg128 @ d32768 | **not claimed (spilled)** |
| pp512 @ d32768 | not claimed (same aborted process) |
| Gate | PASS, attempt 1 |

Memory trace (sampler, ~3 s cadence): baseline at load
start 693.7 MB dedicated / 137.9 MB shared (t = 2.3 s);
dedicated climbed to the 14,885.7 MB peak as the model and
the 32K KV allocated, and shared crossed 1,000 MB to a
1,210.8 MB peak, at which point the sampler killed the
process per protocol. No bench rows were emitted.

## Reading, against the record

- **Same failure as the Q3, slightly wider margin.** The
  depth link's Q3 @ 32768 Vulkan arm peaked at 1,158 MB
  shared and was killed/marked identically. IQ3 peaked
  higher (1,210.8 MB) despite a 0.96 GB smaller file.
- **The shootout headroom was real but at the wrong
  depths.** At d0/d8192 the IQ3's bench peak was
  13,783 MB dedicated vs the Q3's 15,408 MB. At 32K the
  binding constraint is no longer the weight bytes -- it
  is the depth-driven KV/buffer footprint on the Vulkan
  path, which is the same for both files, so both spill.
- **32K on this box, final state of the evidence:**
  Vulkan -- neither UD quant fits (both spill-aborted);
  Lemonade ROCm b1391 -- fits, tg128 86.54 +/- 0.07
  (depth link, fresh process, peak shared 276 MB).
  Anyone needing 32K tonight routes to the ROCm build,
  not to the smaller file.

## Q3 confirmation arm: SKIPPED, by design

The brief allowed a same-night Q3 @ d32768 confirmation
arm only if the IQ3 result was ambiguous. It was not: the
IQ3 crossed the identical spill line the depth link
marked the Q3 at, by a wider margin, behind a passed
gate on attempt 1. No Q3 arm was run.

## Housekeeping / final state

- Final gate **PASS**: no llama-bench / llama-server /
  llama-cli processes remain; GPU back at idle baseline
  (589.3 MB dedicated / 137.4 MB shared); RAM free
  21.75 GB; LM Studio running empty and untouched.
- Nothing installed, downloaded, or left on disk on the
  PC. Script lives Joe-side:
  `~/workspace/joe-link/ext-e6-iq3-32k.py`.
- Job: `20261129-045101-ext-e6-iq3-32k` (state done,
  exit 0; the spill-abort is the script's own protocol
  outcome, not a job failure).
