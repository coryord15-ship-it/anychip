# AnyChip T13 — phase-split placement test (Dec 26, 2026)

**State: DONE — phase-split is DEAD on this rig and tooling; the
implementable cousin, per-workload routing, WINS and is priced below.**
Raw: `results-phase-split.json` (full PC-side record:
`D:\Dropbox\Dropbox\joe-link\anychip-results-phase-split.json`).
Job: `20261226-223342-anychip-phase-split-qwen4`. Card 21.
Rig identical to card 14: official llama.cpp b13721 Vulkan build
(`D:\tools\llamacpp-vulkan-current`), Qwen4-35B-A3B UD-Q4_K_M,
16k context, KV q8_0, temp 0. The two placements:

- **D-fast** — single 9070 XT (pin 0), `--n-cpu-moe 20` (decode champion)
- **P-fast** — split 9070+5700 (pin 0,2, `--tensor-split 2,1`),
  `--n-cpu-moe 0` (prefill champion)

5700 fix set verified in-job before the split legs ran: power scheme
= High performance (GUID 8c5e7fda…), PCIe ASPM AC index 0 (Off).
Devices name-asserted under each pin, as card 14.

## Anchors re-verified in-session (12,000-token prompt + 512 generated)

| config | load wall | prefill (time to last prompt token) | pp tok/s | decode tok/s | total request |
|---|---|---|---|---|---|
| D-fast | 20.4 s | 23.17 s | **517.9** | **45.65** | 34.42 s |
| P-fast | 30.0 s | 7.96 s | **1508.1** | **43.51** | 19.73 s |
| D-fast, warm reload | 8.2 s | 19.73 s | 608.2 | 45.22 | 31.09 s |

Both anchors reproduce card 14 (S: 485.6 / 44.73; R0: 1499.2 / 43.07)
— P-fast within ~1%, D-fast at or above its card-14 marks. The
comparison rests on solid anchors. Rate-math totals reproduce the
measured client walls within 0.04 s on all three legs.

One variance worth naming: D-placement *prefill* is cache-temperature
sensitive (486 cold in card 14 → 518 → 608 warm across runs — it
streams CPU-expert weights from host RAM), while P-fast prefill
(1499 → 1508) and both decode rates are stable run to run. The
reload leg proves the switch-back lands on the same decode rate
(45.22 vs 45.65); its faster prefill is warmth, not a config change
— the arguments were identical.

## The switch cost, measured both directions

| switch | unload | load | total |
|---|---|---|---|
| D → P | 1.93 s | 29.95 s | **32.04 s** |
| P → D | 2.13 s | 8.20 s (warm cache) | **10.53 s** |
| round trip (steady state per request, D home) | | | **42.57 s** |

Unload is ~2 s; the switch price is essentially the load. The warm
P→D load (8.2 s vs 20.4 s cold for the same config) is the OS page
cache holding the 35 GB model after the earlier loads.

**The KV gap, stated plainly:** llama.cpp has no mid-request device
re-placement and no KV-cache handoff between configurations. The
numbers below grade phase-split at its *floor* — unload + load only,
pretending the KV cache teleports into the new config for free. The
only switch llama.cpp can actually perform today is a reload, and a
reload destroys the KV cache, so the real implementation would also
re-pay the full prefill in the decode config. Even the floor loses;
the real thing loses by construction.

## Crossover math (in-session rates)

- Prefill saving, P over D: **1.268 ms per prompt token**
- Decode saving, D over P: **1.075 ms per generated token**
  (at 512 generated tokens that is **0.55 s total** — the entire
  prize for switching to the decode champion)

Phase-split (floor) must beat *both* single-placement totals:

| switch price | beats D-only when prompt > | beats P-only when generation > |
|---|---|---|
| 10.53 s (cheapest measured) | 8,305 tok | 9,792 tok |
| 32.04 s (D→P) | 25,269 tok | 29,793 tok |
| 42.57 s (round trip) | 33,574 tok | 39,585 tok |

Even at the cheapest switch ever measured, the winning window needs
a prompt over ~8.3k **and** a generation over ~9.8k — 18,096 tokens
minimum, **larger than this rig's 16,384-token context**. The window
does not exist inside the context window. At larger contexts it
exists arithmetically and is still unimplementable (the KV gap).

Totals at 512 generated tokens (seconds; 32k/100k rows are rate
extrapolations past the 16k test context, labeled as such):

| prompt | D-only | P-only | split (floor, 10.5 s) | split (round trip) | best |
|---|---|---|---|---|---|
| 2,000 | 15.08 | **13.09** | 23.07 | 55.11 | P |
| 12,000 | 34.39 | **19.72** | 29.70 | 61.74 | P |
| 32,000* | 73.01 | **32.99** | 42.96 | 75.00 | P |
| 100,000* | 204.32 | **78.08** | 88.06 | 120.10 | P |

At 4,096 generated tokens the split floor still never wins
(L=12k: P 102.09 < split 108.22 < D 112.90; L=2k: D 93.59 best).
The pattern is structural: the decode champion's whole edge is
worth ~1.1 ms/token, so any switch priced in *seconds* needs
~1,000 generated tokens per second of switch just to break even
against staying in P — and P's prefill edge is free to anyone who
simply starts there.

## The implementable cousin: routing

Choose the placement per workload (session/request class), pay no
switch. Totals are equal when

**prompt tokens ≈ 0.85 × generated tokens**

(in-session rates; card-14 rates give 0.62 — honest band ~0.6–0.9,
the spread is D-prefill's cache sensitivity). Rule of thumb:
**if the prompt runs longer than ~0.85× the expected reply, serve
from P placement; otherwise from D.** Crossovers in prompt tokens:
reply 128 → 109; reply 512 → 434; reply 4,096 → 3,474.

At the measured leg (12k prompt, 512 reply) routing to P takes the
request from 34.4 s to 19.7 s — **14.7 s saved, 43%** — with no
switch, no new code, nothing but placing the workload on the rig
that wants it. Caveat: routing presumes the server already sits in
the chosen placement. Changing placement costs the switch prices
above (10.5–32 s), so route per session or workload class, never
per individual request — a placement change amortizes only across
a run of similar requests.

## Coherence gate: PASS, all three legs

Fixed temp-0 prompts in every config: correct Paris answer, correct
one-sentence Rayleigh summary, and full 512-token generations
completing at healthy rates on the 12k-token prompt in D, P, and
the reloaded D (the identical deep leg passed card 14's on-text
check). No speed number here was taken on degenerate output.

## Release verification

Nothing left loaded, proven: free VRAM after = baseline exactly
(9070 XT 15,419 / iGPU 15,362 / 5700 XT 7,382 MiB), no
llama-server process remains, system RAM available 22.91 GB before
→ 23.46 GB after (ended higher; the test left nothing resident).
**Q-tip remains DOWN** — this was a bounded test load, unloaded
after, per the standing rule.

## Verdict

**Routing-only. Phase-split is dead — twice over.** At its floor
(free KV handoff that does not exist) its winning window starts at
18.1k tokens, outside this rig's 16k context; and the only switch
the tooling can actually do (reload) throws away the KV cache and
re-pays the prefill, which makes it strictly worse than the
decode-only total it tries to beat. What survives, and is worth
writing into the placement brain: **placement is a routing
decision, not a phase decision** — P placement (split, no CPU
experts) for prompt-heavy work, D placement (single 9070 + CPU
experts) for decode-heavy work, crossover at prompt ≈ 0.85× reply
length, placement changes priced at 10.5–32 s and therefore made
per session, not per request.
