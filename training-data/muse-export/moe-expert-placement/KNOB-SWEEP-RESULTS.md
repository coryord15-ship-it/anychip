# Knob Sweep (#6) + Ubatch Residuals (#4) -- Vulkan b12843

**Date:** Nov 29, 2026, ~2:27-2:45 AM EST
**Order:** overnight chain link (Bob's items #6 and #4).
Subject: the UD-Q3_K_XL
(`Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf`,
13,806,312,608 bytes) from LM Studio's models
folder. Instrument: official Vulkan b12843 at
`D:\YourProject\moe-arm2\vulkan-official\b12843\`.
Protocol, every arm, fresh process:
`llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0
-p 512,4096 -n 128 -d 0 -r 5`.
**Clean-machine gate before every arm** (free
RAM > 8 GB, GPU shared < 400 MB, dedicated
< 2,500 MB, no llama processes; idle baselines
tonight: 1,062 MB dedicated / 80 MB shared
pre-crash, 552-582 / 134-148 post-crash -- see
discards). Shared GPU memory sampled during
every run (spill check). Bench-reported timings
only. Noise floor on record: Vulkan bench
+-0.2%; a knob is called only beyond +-1%.

## Verdicts, one line each

1. **No knob helps.** Of Bob's four Vulkan
   switches, two are actively harmful to switch
   off and two are dead neutral. Stock defaults
   on b12843 are already the right config for
   this model on this card.
2. **The ubatch gain survives -- and it is the
   real #4 answer:** at the final config
   (defaults, FA on, q8_0 KV), pp4096 climbs
   4,058 -> 4,713 (ub 1024) -> **4,965 (ub 2048,
   +22.3%)** with tg128 flat (201.18 -> 201.24).
   Free prefill, no decode cost.

---

## Item 1 -- #6: backend knob sweep

Baseline re-measured first (same session):
pp512 4,553.46, pp4096 **4,058.33**, tg128
**201.04** -- replicates Batch 2's same-session
b12843 figures (4,058.18 / 201.13) to within
0.1%. (The older 2,830.81 pp4096 reference was
the fork bench build, not b12843; it is not
tonight's baseline.)

| Arm | pp512 | pp4096 | tg128 | tg Δ | pp4096 Δ | Verdict |
|---|---|---|---|---|---|---|
| baseline (defaults) | 4,553.46 ± 54.18 | 4,058.33 ± 9.24 | 201.04 ± 1.72 | -- | -- | -- |
| GGML_VK_DISABLE_COOPMAT=1 | 2,320.35 ± 4.43 | 1,510.50 ± 2.25 | 198.25 ± 1.84 | -1.39% | -62.78% | **avoid** |
| GGML_VK_DISABLE_F16=1 | 4,422.74 ± 35.12 | 3,975.96 ± 8.51 | 200.70 ± 1.66 | -0.17% | -2.03% | **avoid** |
| GGML_VK_DISABLE_STREAM_K=1 | 4,541.82 ± 51.50 | 4,058.90 ± 7.60 | 200.91 ± 1.73 | -0.06% | +0.01% | **neutral** |
| GGML_VK_FORCE_MMQ=1 | 4,535.91 ± 58.70 | 4,057.35 ± 7.88 | 201.06 ± 1.78 | +0.01% | -0.02% | **neutral** |

Per knob:

- **DISABLE_COOPMAT -- avoid.** Turning coopmat
  off halves prefill (pp512 -49.0%, pp4096
  -62.8%) and costs 1.4% of decode. The
  cooperative-matrix path is load-bearing for
  prompt math on this card; the disable switch
  is a sanity baseline only, exactly as Bob
  framed it, and the sanity check passes: the
  default path is real and worth ~2.7x at
  pp4096.
- **DISABLE_F16 -- avoid.** Prefill gives back
  2.0-2.9% (beyond the +-1% bar), decode is
  flat (-0.17%, inside noise). Nothing is
  bought by disabling f16; keep the default.
- **DISABLE_STREAM_K -- neutral.** Every delta
  is within +-0.26% -- inside the +-0.2% noise
  floor's neighbourhood and far inside the
  +-1% bar. The merged PR #26199 author's
  "stream-K hurts MoE models" effect does
  **not** reproduce on b12843 with this model:
  on this build the stream-K path is either
  not selected for these Q3_K shapes or its
  RDNA4 tuning already avoids the bad case.
  No reason to set the switch either way.
- **FORCE_MMQ -- neutral.** Bob expected a
  regression on Vulkan; it does not
  materialise. All deltas within +-0.4%.
  Forcing MMQ changes nothing measurable here
  (decode runs the MMVQ path regardless, and
  prefill is already on the MMQ path by
  default at these sizes).

No arm beat baseline by > +1% on tg128 or
pp4096, so **no pairwise combos were run** --
there were no winners to combine. Final config
for the ubatch arms = stock defaults.

## Item 2 -- #4: ubatch residuals at the final config

Same protocol, final config (defaults, FA on,
q8_0 KV), `-ub` varied. ub512 arm is an explicit
re-run of the baseline settings and replicates
it (pp4096 4,058.43 vs 4,058.33).

| ub | pp512 | pp4096 | tg128 | pp4096 Δ vs ub512 | tg Δ |
|---|---|---|---|---|---|
| 512 | 4,542.57 ± 56.59 | 4,058.43 ± 7.71 | 201.18 ± 1.69 | -- | -- |
| 1024 | 4,535.50 ± 46.09 | 4,712.92 ± 3.64 | 200.66 ± 1.56 | **+16.13%** | -0.26% |
| 2048 | 4,524.65 ± 41.96 | **4,964.85 ± 2.97** | 201.24 ± 1.66 | **+22.33%** | +0.03% |

- pp512 is flat across ub, as expected (the
  prompt is smaller than any chunk size).
- **The ub-2048 prefill gain survives.** The
  earlier observation (2,788 -> 3,362, +20.6%,
  on the pre-KV-verdict fork-bench config) was
  not an artifact of that config: on b12843 at
  the final config the same step is worth
  +22.3%, and ub1024 captures most of it
  (+16.1%).
- **No decode cost.** tg128 at ub2048 is
  201.24 vs 201.18 at ub512 (+0.03%); ub1024's
  200.66 (-0.26%) sits inside the +-1% bar.
  Larger prompt chunks do not tax generation.
- No spill at any ub: peak shared GPU memory
  during the runs was 102 MB (ub512), 189 MB
  (ub1024), 229 MB (ub2048) -- the bigger batch
  buffers stay in dedicated VRAM.

**Practical upshot:** for prefill-heavy work on
this box (long prompts, agent loops), `-ub
2048` on the Vulkan build is worth ~+22% and
costs nothing measured. (llama-server's
equivalent is `--ubatch-size 2048`.)

## Gate log (summary)

| Arm | Gate | Notes |
|---|---|---|
| baseline | PASS attempt 1 | RAM 19.98, GPU 1,062/80 |
| disable_coopmat | PASS (3rd poll) | transient llama-bench.exe + RAM dip to 6.94 GB right after baseline exited; recovered, gate passed clean before the run |
| disable_f16 | PASS attempt 1 | |
| disable_stream_k | PASS attempt 1 | |
| force_mmq | PASS attempt 1 | |
| ub512 | PASS attempt 1 | |
| ub1024 | PASS, run crashed, PASS attempt 2 | see discards |
| ub2048 | PASS attempt 1 | at post-crash idle baseline |
| Final check | PASS | no llama procs; LM up, empty; GPU 552/134; RAM free 22.38 GB |

## Discards

- **ub1024, attempt 1: CRASHED** --
  llama-bench exited rc 3221226505
  (0xC0000409, fastfail) with no output.
  Discarded; rerun behind a fresh gate passed
  and produced the table above. Note: after
  the crash the idle baseline itself shifted
  (dedicated 1,062 -> ~552-582 MB, shared
  80 -> ~134-148 MB -- the crash appears to
  have freed some driver/desktop allocations).
  The ub1024 rerun and ub2048 both gated and
  ran at that post-crash baseline, so the
  ubatch comparison is internally consistent;
  the +16/+22% effects are far larger than any
  plausible baseline drift.
- **First sweep submission (job
  20261129-022747-knob-sweep): TOOLING
  DISCARD, entire run.** b12843's llama-bench
  JSON rows carry no `test` field (rows are
  keyed by `n_prompt`/`n_gen`), so the first
  parser matched nothing and every arm came
  back "missing rows". Parser fixed against a
  diagnostic run and the full sweep rerun as
  job 20261129-023404-knob-sweep2 -- all
  numbers above are from the rerun. One
  housekeeping note: at 02:42, after sweep2
  had finished, a llama-bench.exe with the
  model loaded was briefly present (gone by
  02:43, before any further work); the first
  job's process tree appears to have outlived
  its kill and finished an arm ungated. Its
  output was never captured or used, and every
  sweep2 figure was taken behind a passed gate
  and cross-replicates (baseline vs Batch 2 to
  0.1%, ub512 vs baseline to 0.003%), so no
  reported number is affected.
- Machine-state discards: none beyond the
  above. No arm spilled (max shared 229 MB).

## Housekeeping / final state

- LM Studio was never loaded or reconfigured;
  final check confirms it running with **no
  models loaded**.
- No llama-bench/llama-server/llama-cli
  processes remain; GPU at idle (552 MB
  dedicated / 134 MB shared, the post-crash
  baseline), RAM free 22.38 GB.
- Nothing was installed, downloaded, or left
  on disk on the PC. Scripts live Joe-side at
  `~/workspace/joe-link/knob-sweep.py`
  (plus `knob-probe.py`, `knob-diag.py`,
  `knob-finalcheck.py`).
- Jobs: `20261129-022631-knob-probe`,
  `20261129-022747-knob-sweep` (tooling
  discard, superseded),
  `20261129-023211-knob-diag`,
  `20261129-023404-knob-sweep2`,
  `20261129-024212-knob-finalcheck`,
  `20261129-024318-knob-whoproc`,
  `20261129-024409-knob-finalcheck2`.
  ("failed" labels are the known Joe Link
  v1.0 meta-save bug; outputs complete.)
