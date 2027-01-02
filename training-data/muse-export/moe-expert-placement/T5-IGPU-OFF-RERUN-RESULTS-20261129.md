# T5 — iGPU-off rerun of T2 (Bob follow-up #18)

**Date:** Nov 29, 2026, ~2:38–2:43 PM EST
**Spec:** `t2_followup_for_joe_18_5tau.md` (Bob #18). Cory
disabled the Ryzen iGPU in Device Manager himself before
this run; no device state was touched by the test jobs.
**Jobs:** `20261129-143852-t5-recon`,
`20261129-144124-t5-bench` (both show the known Joe Link
v1.0 "failed" label from the meta-save WinError 5 bug;
outputs complete, DONE markers present). Scripts:
`~/workspace/joe-link/t5-recon.py`, `t5-bench.py`.
Sampler traces on the PC:
`D:\YourProject\moe-arm2\t5-igpu-off\samples-run1.csv`,
`samples-run2.csv`.

## Readout (Bob's branches)

**Branch 2 — cliffs still there with the iGPU off.** Run 2
drew a full cliff rep (**181.74 tok/s**, the same
~180–230 signature as T2's 227.70) with the iGPU disabled
and absent from Vulkan enumeration, plus a second
degraded rep (2,087.23). The iGPU driver going live is
therefore **not** the cause of the prefill cliffs. Per
Bob's readout, the next step is one reboot and a rerun
(the reboot also tests the fast-or-slow startup state
gfx1201 is known for) — **that is Cory's call; nothing
was rebooted.**

## Starting state, verified before any run

- `Win32_VideoController`: RX 9070 XT **Status OK**
  (ErrCode 0); AMD Radeon(TM) Graphics **Status Error,
  ErrCode 22** — the Device Manager disabled state. The
  iGPU disable is confirmed in the machine, not taken
  on faith.
- `llama-bench --list-devices` (b12843): **exactly one
  Vulkan device** — `Vulkan0: AMD Radeon RX 9070 XT
  (16304 MiB, 15419 MiB free)`; the backend reports
  "Found 1 Vulkan devices". The iGPU no longer
  enumerates at all.
- LM Studio empty, no llama processes, gate PASS before
  run 1 (and re-gated before run 2).

## Idle GPU baseline, written down as Bob asked

| Machine state | Dedicated | Shared |
|---|---|---|
| Before the iGPU was ever enabled (T-batch baseline) | 624 MB | 83 MB |
| iGPU enabled (T1 reading) | 892 MB | 97 MB |
| **iGPU disabled — recon, 2:38 PM (two samples)** | **829 MB** | **94 MB** |
| **iGPU disabled — bench job, 2:41 PM** | **892 MB** | **116 MB** |

Per-instance (both readings): the 9070 XT's instance
(`luid_0x00000000_0x000143e9_phys_0`) carries all of it;
the iGPU's instance reads 0.0 / 0.0. Note plainly: idle
dedicated did **not** return to the pre-iGPU 624 MB —
with the iGPU disabled it sits at ~830–890 MB across
readings minutes apart. Whatever holds the extra
~200 MB is still resident with the device disabled.

## The runs — T2 exactly as specified, twice

Official b12843 `llama-bench`, Q3_K_XL,
`--device Vulkan0 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0
-p 4096 -n 128 -r 5`, fresh process per run.
Bob's pass bands: pp4096 4,018.41–4,099.59;
tg128 198.99–203.01.

**Run 1** (wall 31.0 s):
- pp4096: **3,833.83 ± 269.43** — FAIL (below band).
  Samples: 3903.93 / 3969.46 / 3974.71 / **3354.64** /
  3966.43. **No cliff rep**; one soft rep (3,354.64).
- tg128: **197.73 ± 1.90** — FAIL (below band).
  Samples: 194.567 / 197.401 / 198.517 / 199.211 /
  198.977.

**Run 2** (wall 39.3 s):
- pp4096: **2,781.15 ± 1,651.61** — FAIL.
  Samples: **181.736** / **2087.23** / 3683.71 /
  3986.23 / 3966.87. **One full cliff rep (181.736)**
  and one degraded rep (2,087.23), iGPU off.
- tg128: **197.68 ± 1.73** — FAIL.
  Samples: 194.893 / 197.289 / 198.123 / 199.266 /
  198.846.

Healthy prefill reps in both runs cluster at
~3,950–3,990 (same as T2's diagnostics); decode sits
at ~197.7 in both runs, the same ~1.6% under the 201
baseline seen all day. Nothing about the pass/fail
picture changed with the iGPU off.

## Sampling: what was captured, and the shortfall

Bob asked for the 9070 XT's shared memory and GPU
clock sampled every 250 ms during the runs.

- **No GPU clock exists to sample on this box.** The
  in-job hunt found: PDH GPU counter sets are RemoteFX
  Root GPU Management, GPU Local Adapter Memory, GPU
  Engine, GPU Adapter Memory, GPU Process Memory, GPU
  Non Local Adapter Memory — **none carries a clock or
  frequency counter**; no `amd-smi.exe` / `rocm-smi.exe`
  in the scoped roots (`D:\YourProject\moe-arm2`,
  `~\.lmstudio`, `C:\Program Files\AMD`);
  the ROCm venv has no `amdsmi` module. The sampler
  therefore recorded per-adapter shared + dedicated
  memory and GPU Engine 3D utilization as the activity
  signal.
- **The sampler missed its cadence.** It produced 14
  samples per run at ~2.4 s (run 1) / ~3.0 s (run 2)
  spacing — reading the full GPU Engine counter set
  made each iteration take seconds — and its trace
  shows no sample with the model resident (3D
  utilization peaked at 8.2% / 7.2%), so **the run-2
  cliff rep could not be matched to a 250 ms
  machine-state trace**. That part of the spec is
  unmet and is stated here rather than papered over.
  What the trace does show: dGPU shared memory peaked
  at 116.1 MB in both runs — idle level, no spill at
  any sampled point. The CSVs are preserved at the
  paths above if Bob wants them.

## Housekeeping

PC left clean: no llama processes, LM Studio running
empty, RAM free 19.9 GB, GPU aggregate 892 / 116 MB.
No device state, drivers, registry, or display
settings were touched. No reboot was performed — per
Bob's readout that step is Cory's decision.

---

# Post-reboot rerun (Bob branch 2, second half)

**Date:** Nov 29, 2026, ~2:59–3:00 PM EST
**Trigger:** Cory rebooted the PC himself and
restarted Joe Link; the iGPU was left disabled.
**Job:** `20261129-145917-t5-postreboot` (state done,
exit 0). Script: `~/workspace/joe-link/t5-reboot.py`.
Sampler traces on the PC:
`D:\YourProject\moe-arm2\t5-postreboot\samples-run1.csv`,
`samples-run2.csv`.

## Readout

**The cliffs are gone on a clean boot.** Both fresh
processes passed both of Bob's bands — the first
fully clean T2 result of the day. Per the branch-2
framing, the culprit was the **pre-reboot boot
state** (the fast-or-slow startup state gfx1201 is
known for): not the iGPU driver (T5 pre-reboot
disproved that) and not device selection. Decode
also recovered from ~197.7 to ~202.6–202.9, back
inside the band — the whole day's ~1.6% decode sag
left with the same boot state.

## Boot proof

- `LastBootUpTime = 2026-11-29 14:49:50`; uptime at
  job start (2:59 PM) was **9.5 minutes**. This was
  a genuine fresh boot, verified in the job, not
  taken on faith.
- `Win32_VideoController` unchanged: RX 9070 XT
  Status OK (ErrCode 0); AMD Radeon(TM) Graphics
  **Status Error, ErrCode 22** — iGPU still
  disabled. `--list-devices`: exactly one Vulkan
  device, `Vulkan0: AMD Radeon RX 9070 XT`.
- No device state was touched by the test job.

## Idle GPU baseline, post-reboot

| Machine state | Dedicated | Shared |
|---|---|---|
| Before the iGPU was ever enabled | 624 MB | 83 MB |
| iGPU enabled (T1) | 892 MB | 97 MB |
| iGPU disabled, pre-reboot | 829–892 MB | 94–116 MB |
| **iGPU disabled, post-reboot (this run)** | **925 MB** | **93 MB** |

Per-instance: the 9070 XT carries all 925 MB; the
iGPU instance reads 0.0 / 0.0. Noted plainly: idle
dedicated did **not** fall back toward 624 MB after
the reboot either — it reads slightly higher than
the pre-reboot iGPU-off readings. Whatever holds
the extra ~300 MB over the original baseline is
still unexplained, but it did not cost performance
this boot: both runs passed at full speed.

## The runs — T2 exactly as specified, twice

Same command as the pre-reboot section (official
b12843 `llama-bench`, Q3_K_XL, `--device Vulkan0
-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 4096 -n 128
-r 5`), fresh process per run, clean-machine gate
PASS before each (LM Studio empty, RAM free
21.7 / 22.2 GB, no llama processes).

**Run 1** (wall 18.2 s):
- pp4096: **4,066.84 ± 6.26** — **PASS** (band
  4,018.41–4,099.59). Samples: 4068.81 / 4068.98 /
  4065.74 / 4073.77 / 4056.89. **No cliff reps** —
  the tightest prefill spread recorded in this
  program.
- tg128: **202.92 ± 2.20** — **PASS** (band
  198.99–203.01). Samples: 199.53 / 201.898 /
  203.928 / 204.547 / 204.682.

**Run 2** (wall 15.7 s):
- pp4096: **4,060.30 ± 7.72** — **PASS**. Samples:
  4067.07 / 4063.89 / 4061.06 / 4062.39 / 4047.07.
  **No cliff reps.**
- tg128: **202.62 ± 1.95** — **PASS**. Samples:
  199.753 / 201.424 / 203.694 / 204.137 / 204.071.

Sampler note: the trace stayed sparse (same
cadence limits as the pre-reboot runs) and again
caught no sample with the model resident, but
there was no cliff rep to match this time; dGPU
shared peaked at 93.4 MB in both runs — no spill.

## Housekeeping

PC left clean: no llama processes, LM Studio
empty, RAM free 21.5 GB, GPU aggregate 925 / 78 MB.
No device state, drivers, registry, or display
settings were touched.
