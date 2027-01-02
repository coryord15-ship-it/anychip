# AnyChip card 14 — resident-weight split serving test (Dec 26, 2026)

**State: DONE — the resident split LOSES at equal --n-cpu-moe.**
Raw: `results-resident-split.json`. Jobs: download
`20261226-101756`, card flip `20261226-101818`, main test
`20261226-101832-anychip-resident-split-qwen4`, fetches
`20261226-102224` / `20261226-102241`.

## The build that unblocked it

Cory approved the download at 10:16 AM ("Download"). Landed the
current official release straight from ggml-org/llama.cpp GitHub
releases: **tag b13721**, asset `llama-b13721-bin-win-vulkan-x64.zip`
(31,191,694 bytes, size verified after download), URL
https://github.com/ggml-org/llama.cpp/releases/download/b13721/llama-b13721-bin-win-vulkan-x64.zip
— installed at `D:\tools\llamacpp-vulkan-current`
(`llama-server --version`: 1.2.0-dev, build 13721, commit 9835ebd03).
Device listing verified by name before the test: Vulkan0 = RX 9070 XT
(15,419 MiB free), Vulkan1 = iGPU (15,362), Vulkan2 = RX 5700 XT
(7,382) — the recorded baselines, exactly. LM Studio was not touched.
The harness ran as designed; the only change was BIN_DIR pointing at
the new build.

## Numbers (16k context, KV q8_0, temp 0, server-reported timings)

| config | shape | load wall | deep pp tok/s | deep tg tok/s |
|---|---|---|---|---|
| **S** single 9070 | pin 0, --n-cpu-moe 20 | 24.6 s | 485.6 | **44.73** |
| **R** resident split | pin 0,2, split 2,1, --n-cpu-moe 20 | 9.6 s (warm cache) | 469.3 | **38.77** |
| **R0** split, no CPU experts | pin 0,2, split 2,1, --n-cpu-moe 0 | 33.6 s | **1499.2** | 43.07 |

Deep leg = 12,000-token prompt + 128 generated, the steady-state
comparison. The recorded single-card champion (44–46 tok/s) reproduced
in-session as S's 44.73 — the A/B is internally valid. Short-prompt
decode (S 12.3/24.7, R 31.7/34.6, R0 43.6/43.5) is not the comparison:
S ran first in a fresh server and ate shader-compile/warmup in its
short legs (first prompt eval: 789.8 ms/token).

## Joint accounting — why the split lost

The designed A/B is S vs R: equal --n-cpu-moe 20, the only variable is
where the GPU-resident share sits.

- **Decode joint: +3.44 ms/token** (22.36 ms S vs 25.80 ms R) =
  **−13.3%**. It is not activation bytes — a 2560-wide hidden state is
  ~5–10 KB per crossing. It is the per-layer device sync plus the
  slower card gating every layer it holds: under the 2,1 split the
  5700 XT (warp 32, no int-dot, roughly half the 9070 XT's class)
  holds a third of the tensors, and every split layer waits on it.
- **Prompt-eval joint: −3.4% only.** Amortized over 2048-token
  ubatches the same sync nearly vanishes — the split tax is a
  per-token sync tax, not a bandwidth tax.
- **Staging: charged once, and it doesn't save the split.** Weights
  stage at load (walls above) and stay resident; T4's 6.5 ms-per-call
  staging tax is gone by construction. Residency removed that tax and
  the split *still* lost — the remaining joint costs more than the
  second card contributes at decode time.
- **The CPU-expert tax is a prompt tax, not a decode tax.** R0's
  headline (pp 1499.2, 3.1× S) comes from evicting the 20 CPU-resident
  MoE layers: prompt processing fires experts for every prompt token,
  so CPU layers gate the whole pass; decode fires ~8 experts/token,
  so the same layers cost ~nothing (S decode = champion). The lever
  for prompt-heavy work is fewer CPU-expert layers — not a second card.
- **R0 is not pure VRAM residency.** llama.cpp's own fit check warned
  in both split configs: "failed to fit params to free device memory:
  n_gpu_layers already set by user to 99, abort" — the model does not
  fit the 22.8 GB of free VRAM; the forced -ngl 99 with mmap serves
  the overflow from host memory (ReBAR is on). R0 = split + RAM-over-
  PCIe residency. Note: this build's server logs print no per-device
  buffer-size lines, so this accounting rests on the server's reported
  timings, the fit warnings, and the device listings.

## Coherence gate: PASS, all three configs

Fixed temp-0 prompts produced correct, coherent text everywhere:
Paris answer with valid reasoning; a correct one-sentence Rayleigh
summary of the blue sky; 12k-token continuations stayed on the
prompt's text. No degenerate output — every speed grade is on real
text. (The EXL3 lesson held: no speed number was taken on garbage.)

## Verdict

**Residency split vs single card at equal --n-cpu-moe: LOSS.**
Deep decode 38.77 vs 44.73 tok/s (−13.3%), prompt eval a wash. For
Q-tip serving on this rig, the single 9070 XT + CPU experts remains
the champion configuration for decode. The second card only earns its
place if a future shape changes the joint math (e.g. a much larger
model where the single card cannot hold the GPU share at all — and
even then, R0 shows the overflow quietly becomes RAM residency).

## Release verification

Nothing left loaded, proven: free VRAM after = baseline exactly
(9070 XT 15,419 / iGPU 15,362 / 5700 XT 7,382 MiB). System RAM
available 20.93 GB before → 25.36 GB after (ended higher — other
system activity freed memory in the window; the test left nothing
resident). Each server was terminated before the next config; the
agent is idle. **Q-tip remains DOWN.**

## History — the blocked first attempt (Dec 26, 09:18)

The first run of this harness died ~4 s into every config's load with
`unknown pre-tokenizer type: 'qwen4'`: the PC's only standalone Vulkan
build (`bob-endmodel\llamacpp\vulkan`) predates Qwen4 support. Ruled
out on evidence at the time: the bob zips (no Vulkan DLL), src_bob10
(no server), Unsloth's build (ROCm-only), LM Studio's backends
(current but off-limits — and still untouched). The sizing fact from
that attempt stands and was confirmed by this run's fit warnings: the
GGUF is 35.18 GB on disk against 22.8 GB of free VRAM, so pure-GPU
residency was never on the table; the honest comparison was always
S vs R at equal --n-cpu-moe, and it is the one reported above.
