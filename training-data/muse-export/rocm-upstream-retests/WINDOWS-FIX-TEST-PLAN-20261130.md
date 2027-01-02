# Windows test of the combined hipBLASLt fix — PRs #16497 + #16616

**Status: PREPARED Nov 30, 2026 — waiting on Cory's go. Nothing has been installed or run.**

## What landed

Nov 30, 2026, 3:45 AM EST — klin-amd (AMD, author of fix PR #16616) posted on
ROCm/rocm-libraries issue #16496:
https://github.com/ROCm/rocm-libraries/issues/16496#issuecomment-7273302556

CI test packages containing BOTH gfx1201 GridBased fixes (#16497 + #16616).
Linux was timed on an R9700. **Windows only passed CI's install smoke test —
nobody has run it on a real Windows 9070 XT yet.** The artifact bucket keeps
the packages 45 days.

Windows install (from klin's post, verbatim):

```
pip install "rocm[libraries,devel,device-gfx1201]" --pre ^
 --find-links=https://therock-ci-artifacts-external.s3.amazonaws.com/ROCm-rocm-libraries/46351219655-windows/python/index.html
```

Linux results klin posted (torch.mm, FP16/BF16, develop vs these packages):
- M 640/768/896/1024 x 4096 x 4096: **1.7x – 1.9x** ← Cory's #16604 band
- 1024 x 2048 x 2048: 3.1x – 3.4x
- 1088/3136 x 4096 x 4096: 5.8x – 7.4x
- 8192 x 8192 x 8192: 1.19x

## The test (when Cory says go)

1. **Isolation first.** Fresh venv on the PC for this package only. The
   production venv-rocm10 (torch 2.16.0a0+rocm10.3) and LM Studio stay
   untouched. Cleanup afterwards = delete the venv.
2. **Clean-machine gate before any number counts** (Bob's rule): free RAM
   above ~8 GB, shared GPU memory near idle baseline, LM Studio empty
   (verify no model preloaded — loading on top OOMs the PC), GPU counters at
   idle. A run that fails the gate or degrades mid-run is discarded and
   rerun, never reported.
3. **Shapes — Cory's own #16604 retest set**, torch.mm FP16 and BF16:
   M = 640, 768, 896, 1024, 2048 at N = K = 4096, plus M = 320 x 4096 x 4096
   (the case from #16604 that PR #16616 boxes at 1.69x/1.71x).
4. **Correctness:** outputs bit-compared against the current build on the
   same shapes — the retest standard from Nov 28/29 (bit-identical or say so).
5. **Report in retest format:** TFLOPS per shape for stock vs fixed package,
   speedup column, hashes of the installed DLLs, bench-reported timings only
   (no client wall-clock).
6. **Packaging:** single-file Joe Link job, santa PASS on both keys before it
   ships, pure-ASCII audit. No autostart, nothing added to startup.
7. **Posting:** Joe drafts the results comment for #16496 (and a one-line
   pointer on #16604). Cory approves before anything posts — same rule as
   the Nov 29 run.

## Why this is worth Cory's morning

- The fix PR already cites his issue #16604 by number. A verified Windows
  result from the actual reporter, on the actual card, is the strongest
  follow-up he can put on that thread.
- AMD has no Windows data point for these packages — klin said so in the
  post. Cory's bench is the one that can produce it.
- The 45-day artifact window means "later" has a hard edge: roughly
  mid-January 2027 before the packages disappear.
