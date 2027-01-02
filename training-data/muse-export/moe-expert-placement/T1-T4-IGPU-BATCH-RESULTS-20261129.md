# T1–T4 — The iGPU Batch (Bob's #17)

**Date:** Nov 29, 2026, ~1:51–2:12 PM EST
**Occasion:** Cory enabled the Ryzen iGPU in the BIOS (it was in
"Error" status through the whole N-queue and both confirm runs).
Bob's batch #17 checks that nothing the program depends on moved:
device enumeration, pinned speed, LM Studio's GPU choice, and the
open T4 question — was Confirm 2's agent-loop drop (183.36 vs N6's
192.88) caused by the ngram combo or by `GGML_VK_DISABLE_MMVQ`
riding along?
**Jobs:** `20261129-135152-t1-device-check`,
`20261129-135339-t2-speed-pinned`, `20261129-135644-t2-diag`,
`20261129-140032-t2-unpinned-id`, `20261129-140226-t3-lmstudio`,
`20261129-140540-t4-loop-split`. (Several show the known Joe Link
v1.0 "failed" label — the meta-save WinError 5; every payload ran
end to end with its DONE marker and the final states verified
clean.)
**Gate discipline:** clean-machine gate before every test and
every arm. **Baseline shift, recorded per instructions:** with
the iGPU enabled, idle aggregate GPU memory is now **892 MB
dedicated / 97 MB shared** (was 624 / 83). Per-instance counters
show the idle load sits on one LUID (891.8 / 96.5); the iGPU's
instance reads 0. The hard gate (RAM free > 8 GB, LM Studio
empty, no llama processes) passed on every attempt; idle free
RAM is ~19.8–20.0 GB (was ~20.2–20.5).

---

## T1 — Device check: PASS

`llama-bench --list-devices` (b12843), **verbatim**:

```
Available devices:
  Vulkan0: AMD Radeon RX 9070 XT (16304 MiB, 15419 MiB free)
  Vulkan1: AMD Radeon(TM) Graphics (16171 MiB, 15362 MiB free)
load_backend: loaded RPC backend from D:\YourProject\moe-arm2\vulkan-official\b12843\ggml-rpc.dll
ggml_vulkan: Found 2 Vulkan devices:
ggml_vulkan: 0 = AMD Radeon RX 9070 XT (AMD proprietary driver) | uma: 0 | rebar: 1 | fp16: 1 | bf16: 1 | fp4: 0 | warp size: 64 | shared memory: 32768 | int dot: 1 | matrix cores: KHR_coopmat
ggml_vulkan: 1 = AMD Radeon(TM) Graphics (AMD proprietary driver) | uma: 1 | rebar: 1 | fp16: 1 | bf16: 0 | warp size: 32 | shared memory: 32768 | int dot: 1 | matrix cores: none
load_backend: loaded Vulkan backend from D:\YourProject\moe-arm2\vulkan-official\b12843\ggml-vulkan.dll
load_backend: loaded CPU backend from D:\YourProject\moe-arm2\vulkan-official\b12843\ggml-cpu-zen4.dll
```

`llama-cli --list-devices` prints the same two "Available
devices" lines. `--help` confirms the pin flag's spelling:
`-dev, --device <dev0/dev1/...>` (default: auto).

Answers to Bob's three questions:

- **The 9070 XT is Vulkan0** — enumeration order did not change.
- **The iGPU shows up**: Vulkan1, "AMD Radeon(TM) Graphics",
  uma: 1, warp size 32, no matrix cores, 16,171 MiB (system RAM).
- **iGPU status is no longer "Error."** `Win32_VideoController`:
  - `AMD Radeon RX 9070 XT | Status: OK | PNP: PCI\VEN_1002&DEV_7550&… | Driver: 32.0.32029.2010`
  - `AMD Radeon(TM) Graphics | Status: OK | PNP: PCI\VEN_1002&DEV_13C0&… | Driver: 32.0.21045.29003`
- **All three monitors are still on the 9070 XT** (PnP
  parentage, same method as Confirm 1): the three active
  (status OK) monitor devices — Samsung Odyssey (SAM79E0),
  CR270C (HGC2700), Dell (DELF097) — all parent to
  `PCI\VEN_1002&DEV_7550` (the 9070 XT). Nothing was changed.
  (The remaining monitor entries are stale "Unknown" ghosts
  parented to a long-gone RX 5700 XT / BasicDisplay.)

**T1 output — the device index to use from now on: `Vulkan0`**
(pin form: `--device Vulkan0`).

## T2 — Speed recheck with the GPU pinned: FAIL (as specified)

The specified run (fresh process, `--device Vulkan0`,
`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 4096 -n 128 -r 5`):

| Arm | pp4096 | tg128 | Bob's line | Verdict |
|---|---|---|---|---|
| **Pinned** | 2155.78 ± 1839.71 | 198.69 ± 1.08 | pp 4018.41–4099.59; tg 198.99–203.01 | **FAIL / FAIL** |
| Unpinned | 3229.41 ± 1663.27 | 197.88 ± 1.90 | (record only) | — |

tg128 misses its floor by 0.30 tok/s (0.15%). pp4096's mean is
destroyed by its standard deviation — and the diagnostics show
why, and show that device selection is not the problem:

**Diagnostics (same afternoon, all gated, all on Vulkan0):**

- Pinned, `-r 3`, no other change: pp4096 **3909.39 ± 117.46**
  (samples 3773.76 / 3975.95 / 3978.46), tg128 196.58 ± 2.37
  (samples rising 193.86 → 197.75 → 198.14).
- Pinned, `-r 5`, **iGPU masked** (`GGML_VK_VISIBLE_DEVICES=0`;
  the backend reported "Found 1 Vulkan devices"): pp4096
  2865.28 ± 1554.35 — samples **3955.29 / 227.70 / 3376.83 /
  3983.58 / 2783.02**. One rep in five fell off a cliff
  (227.70 tok/s = ~18 s for one prefill), with the iGPU not
  even visible to the process. tg128 198.23 ± 1.79 (samples
  rising 195.47 → 199.94).
- Three fresh pinned processes, `-r 1` each: pp4096 3748.75 /
  3977.32 / 3961.08; tg128 195.18 / 194.75 / 195.85.
- Unpinned, `-r 1` (device-identification run): pp4096
  **3980.23**, tg128 196.99, JSON rows read `devices= auto`,
  **`main_gpu= 0`**, split_mode layer.

**Reading of the failure.** Healthy prefill reps today cluster
at ~3,750–3,985 (centered ~3,950, ≈2.7% under the 4,059
baseline); intermittently a rep collapses to ~228 tok/s, and
whether a 5-rep mean passes depends on how many cliff reps it
draws (the specified pinned run drew badly; the `-r 3` rerun
drew none and still centered ~3.7% low). Decode is consistently
~1–3% under the 201 baseline in every run today (194.75–198.69),
with within-run samples trending upward — a clock-ramp shape.
The obvious BIOS side-effects are ruled out by direct check:
**EXPO is intact** (`ConfiguredClockSpeed 6400` on both sticks),
the power plan is **High performance**, ReBAR still reads 1 in
the device line, and enumeration order is unchanged. What is
left is a today-machine-state effect that arrived with the BIOS
edit — decode a hair low, prefill a few percent low with rare
catastrophic reps — **not** a device-selection problem. The
pin works exactly as intended.

**Is leaving `--device` off dangerous? No — for device choice.**
Auto still lands on `main_gpu 0` = Vulkan0 = the 9070 XT
(direct JSON evidence above; full speed and a 16 GB VRAM fit
confirm it). That safety rests on enumeration order, which
happened not to change — the pin removes the reliance, and it
goes into the daily line below.

## T3 — LM Studio picks the right GPU: PASS

- Gate: LM Studio verified **empty before the load** (Cory's
  rule), RAM free 19.8 GB. `lms runtime ls` before and after:
  **`llama.cpp-win-x86_64-amd-rocm-avx2@2.83.0` is the selected
  engine** (checkmark in the SELECTED column).
- JIT load of the Q3 succeeded; the spawned command line
  (verbatim, API key redacted) runs from the ROCm backend
  folder with `--main-gpu 0` and `--flash-attn on`:
  `…\extensions\backends\llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0\llama-server.exe --model …Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf … --main-gpu 0 … --flash-attn on …`
- The server log assigns work to the discrete card, not the
  iGPU: `layer 0 is assigned to device ROCm0`, and the
  (known-cosmetic, #1163) rocblaslt message names
  **`gfx1201`** — the 9070 XT's architecture. While loaded,
  aggregate dedicated GPU memory read **15,971 MB** — the
  model resident in the 9070 XT's VRAM; the UMA iGPU has no
  dedicated memory to hold it.
- Battery prompt (the matched "code" prompt, temp 0, 300
  tokens): **decode 142.69 tok/s** — Bob's ~143, on the line.
- Unloaded with `lms unload --all`; verified empty; LM Studio
  left running empty on the ROCm runtime, as found.

## T4 — Split the agent-loop drop: CASE 1 (combo ≈ control)

Method: the exact N6 5-turn loop (same constructed turns, same
sampling temp 0.7 / top-p 0.8 / top-k 20, max 500 tok/turn,
server-reported timings), stacked b12843 server at `-c 16384`,
q8_0 KV, `-fa 1`, `--ubatch-size 2048`, `--jinja`, now with
**`--device Vulkan0`** pinned. **No `GGML_VK_DISABLE_MMVQ`
anywhere** — each launch scrubbed every `GGML_VK_*` key from
the server environment and asserted the scrub in its log.
Four fresh servers, gate before each, order combo → control →
control → combo (second pass reversed, per Bob).

| Arm | Session decode (tok/s) | Per-turn decode |
|---|---|---|
| pass1-combo | 184.62 | — |
| pass1-control | 184.68 | 180.05 / 173.68 / 164.10 / 242.46 / 164.05 |
| pass2-control | 186.54 | — |
| pass2-combo | 186.04 | 179.66 / 181.38 / 155.03 / 249.94 / 164.09 |

- **Combo mean 185.33 vs control mean 185.61 → −0.15%.**
  Dead even, far inside Bob's ~2% band.
- **Readout — Bob's case 1 fires: the Confirm 2 drop came
  from MMVQ-off, and the combo stays in the daily recipe.**
  (Confirm 2's combined run, 183.36, sits below both of
  today's arms, consistent with the toggle being the drag.)
- Context honesty: both of today's arms sit ~4% under N6's
  single-session 192.88 — the same today-effect T2 measured
  (and N6 was one temp-0.7 session, not a mean). The
  comparison Bob asked for is arm-against-arm, same day, same
  machine state, and it is unambiguous. Cache behavior matched
  N6 (about 76% of presented tokens served from the slot
  cache). One arm (pass2-combo) drew a slow prompt-processing
  turn (4,138.9 ms total prompt time vs ~1,139 ms for the
  others — the same prefill intermittency T2 caught); it does
  not touch the decode figure.

## The final daily launch line (with `--device` added)

```
llama-server -m ~\.lmstudio\models\unsloth\Qwen3-Coder-30B-A3B-Instruct-GGUF\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf --device Vulkan0 -c 16384 -ctk q8_0 -ctv q8_0 -fa 1 --ubatch-size 2048 --spec-type ngram-mod,ngram-map-k4v --jinja
```

(b12843 `llama-server.exe`; `-t 12 -np 1 -ngl 99` as in every
run. The 32K form confirmed yesterday stands, with the pin
added: same line with `-c 32768 -ctv q4_0`. No MMVQ env var —
Confirm 2 + T4 together close that question: bench-only, a
drag in the server.)

## Scoreboard

| Test | Verdict |
|---|---|
| T1 device check | **PASS** — 9070 XT is Vulkan0, iGPU healthy as Vulkan1, monitors unmoved |
| T2 pinned speed | **FAIL as specified** — tg128 198.69 vs ≥198.99; pp4096 mean wrecked by cliff reps (healthy reps ~3,950). Not a selection problem; unpinned auto still picks the 9070 XT |
| T3 LM Studio GPU pick | **PASS** — ROCm runtime, ROCm0 / gfx1201, decode 142.69 ≈ 143, left empty on ROCm |
| T4 loop split | **CASE 1** — combo 185.33 vs control 185.61 (−0.15%); the drop was MMVQ-off; combo stays in the recipe |

## Housekeeping

PC left clean: no llama processes, LM Studio running empty on
the ROCm runtime, RAM free 19.8 GB, GPU at the new idle
baseline (892 / 97 MB). Nothing outside the test jobs was
touched — no drivers, no registry, no display settings.
Scripts: `~/workspace/joe-link/t1-device-check.py`,
`t2-speed-pinned.py`, `t2-diag.py`, `t2-unpinned-id.py`,
`t3-lmstudio.py`, `t4-loop-split.py` (session content lifted
verbatim from `n6-agent-loop.py` by `build_t4.py`).
