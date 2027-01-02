# MoE Placement Test -- Arm 1 Baseline, Control Article

**Date:** Nov 28, 2026, ~7:16 PM EST
**Route:** Joe Link job `20261128-191629-moe-arm1-gptoss` on Cory's PC
**Article:** openai/gpt-oss-20b (MXFP4, ~12 GB, 32 experts) -- the
control: it fits fully in the 9070 XT's 16 GB VRAM, so placement
does not bind. Primary article (Qwen3-Coder-30B-A3B) still pending.
**Placement:** LM Studio default (Arm 1). JIT load via chat call.
**Settings:** temperature 0, 300 max tokens per prompt, fixed battery.

## Numbers

- JIT load + first tokens: **11.7 s**
- code: 300 tok in 4.8 s = **63.11 tok/s**
- math: 300 tok in 5.8 s = **51.39 tok/s**
- story: 300 tok in 5.8 s = **51.86 tok/s**
- chat: 300 tok in 5.7 s = **52.32 tok/s**
- **Mean: 54.67 tok/s**

## Notes

- Pre-load state verified empty minutes earlier via Joe Link ping
  (all 7 models not-loaded, 23.3 GB RAM free). The job's own
  /api/v0 state parse had a bug and fell through; the load was
  clean regardless. Guard gets fixed before the 30B job.
- The job's "failed" label in Joe Link is the known v1.0
  meta-save bug (Dropbox lock); the job ran to completion.
- First real MoE baseline numbers on this rig. The 30B is the
  article where placement actually binds -- and the one whose
  load hard-locked the PC earlier tonight (job-046). It runs
  only on Cory's explicit word, with a changed approach.
