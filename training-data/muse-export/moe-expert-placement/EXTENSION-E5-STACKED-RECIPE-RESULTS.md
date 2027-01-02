# Extension E5 -- The Stacked Recipe: Do the Night's Wins Compose?

**Date:** Nov 29, 2026, ~4:47 AM EST (overnight chain)
**Question:** tonight produced four separate wins on
the Q3 -- Vulkan b12843 serving (194.44), ubatch 2048
(+22.3% bench prefill), ngram-mod (2.15-2.17x
rewrites), and prompt-cache reuse (95.8% saving).
Do they stack in ONE server config, or do they
interfere? One fresh stacked server, three
measurements, server-reported timings only,
clean-machine gate before each server launch.
**Job:** `20261129-044703-ext-e5-stacked` (its
"failed" label is the known Joe Link v1.0 meta-save
WinError 5; the payload ran end to end --
"E5 STACKED DONE" -- and the final state verified
clean).

## The recipe (exact command line)

```
D:\YourProject\moe-arm2\vulkan-official\b12843\llama-server.exe -m ~\.lmstudio\models\unsloth\Qwen3-Coder-30B-A3B-Instruct-GGUF\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf --host 127.0.0.1 --port 18099 -c 16384 -ctk q8_0 -ctv q8_0 -t 12 -np 1 -ngl 99 -fa 1 --ubatch-size 2048 --spec-type ngram-mod
```

Phase B (rewrites) added `--jinja`, mirroring
Batch 2 arm 2's method exactly; everything else
identical. Prompt cache: no cache flags at all --
pure defaults.

## Gate log

| Check | Result |
|---|---|
| Phase A pre-load | PASS -- LM empty, RAM free 21.4 GB, GPU 589 / 137 MB |
| Phase A loaded | GPU 14,944 ded / 267 shared MB; RAM free 8.6 GB |
| Phase A after battery | GPU 14,975 / 321 MB; RAM free 8.4-8.5 GB; no trip |
| Phase B pre-load | PASS -- LM empty, RAM free 21.7 GB, GPU 589 / 137 MB |
| Phase B loaded | GPU 14,944 / 266 MB; RAM free 8.6 GB |
| Phase B during tasks | shared peaked 466 MB; no trip |
| Final | no llama-server processes; LM empty; RAM free 21.7 GB; GPU 589 / 137 MB (idle baseline) |

Zero discards. Loaded host-RAM delta (~12.8 GB)
matches the plain matched run's (~13.2 GB) -- the
stack costs no extra host memory; tonight's lower
absolute free RAM (8.4 GB floor vs 12.4 on Nov 28)
is lower pre-load free RAM (21.4 vs 25.6 GB), and it
stayed above the 8 GB discard trip throughout.

## Run 1 -- matched battery on the stacked config

Exact battery and method of the matched test
(code/math/story/chat, temp 0, 300 tok, one unscored
warmup, two scored passes). Reference: plain Vulkan
server **194.44** (passes 194.75 / 194.12).

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| warmup | 190.69 | -- | -- | -- | -- |
| 1 | 367.78 | 192.33 | 192.88 | 192.87 | **236.46** |
| 2 | 654.55 | 273.49 | 213.02 | 272.05 | **353.28** |

**Grand mean as measured: 294.87 tok/s.** Read it
in two parts, because the decomposition is the
finding:

- **First-sight prompts: ngram-mod is neutral, as
  predicted.** Pass 1's three never-seen prompts
  (math/story/chat) decoded at 192.33-192.88 --
  the plain server's 194.44 within ~1%. The stack
  costs nothing on fresh chat-style work.
- **Repeat-sight prompts: ngram-mod's session
  memory pays out hard.** The pass-1 code prompt
  (367.78) was a verbatim repeat of the warmup
  generation, and in pass 2 every prompt was a
  repeat of pass 1: code 654.55, math 273.49,
  chat 272.05, story 213.02 (draft counts appear
  in pass 2 for all four; pass 1 shows draft
  activity only on the warmup-repeat code prompt).
  The matched battery repeats its prompts by
  design, so 294.87 is a *repeat-heavy* figure,
  not a fresh-prompt rate. But the shape is
  exactly an agent loop's shape -- regenerate,
  revise, re-ask over the same material -- so the
  bonus is real where Cory's actual workload
  repeats itself, and it is free: no VRAM, no
  output change (speculation is verified against
  the base model).

## Run 2 -- rewrites on the stacked config

Exact Batch 2 arm 2 run 2 method (files
server-tokenized at exactly **1,597 tokens** each,
temp 0, max 2600 tok). Reference: b12843 +
ngram-mod at ub defaults, **389.57** mean
(391.60 / 388.88 / 388.22).

| Task | Stacked (tok/s) | Draft acceptance |
|---|---|---|
| process_batch -> run_batch | 391.42 | 0.74479 (1144/1536) |
| compute_totals -> aggregate_totals | 387.48 | 0.72062 (1153/1600) |
| render_report -> build_report | 385.94 | 0.71688 (1147/1600) |
| **Mean** | **388.28** | ~72-74% |

Draft acceptance is **identical to Batch 2 to the
token** (1144/1536, 1153/1600, 1147/1600) -- same
drafts, same output, only the ubatch flag differs.

**The one interaction that does NOT compose:
ubatch 2048 adds nothing to rewrites** (388.28 vs
389.57, -0.3%, a tie inside the noise floor). It
was never positioned to: a rewrite is ~4.1 s of
decode against ~0.33 s of prefill for its
1,665-token prompt, so even a large prefill gain
is worth ~1-2% of task time. ub2048's win lives
in long-prompt prefill (run 3), not here. No
interference either -- ngram's 2.15x survives the
stack intact (388.28 vs the ~180.6 no-spec base
is 2.15x).

## Run 3 -- long prompt + same-prefix follow-up

Exact steam-engine passage of the cache link
(3,665-token prompt family, 48 tok generated,
temp 0), back to back on the stacked server, cache
at pure defaults (the cache link's run carried
`--cache-reuse 256`; this one deliberately does
not).

| Request | Tokens processed | Prompt time | Prompt rate | Gen (48 tok) |
|---|---|---|---|---|
| A -- full prompt | 3,662 (+3 cached) | 782.69 ms | **4,678.7 tok/s** | 169.81 tok/s |
| B -- same prefix, new question | **17** (+3,649 cached) | **43.81 ms** | 388.1 tok/s (on the 17) | 170.33 tok/s |

- **Cache reuse engages at defaults, unchanged:**
  request B reprocessed 17 of 3,666 tokens (99.5%
  from cache), prompt time 43.81 ms vs request A's
  782.69 -- a **94.4% saving** (cache link at
  `--cache-reuse 256`: 45.69 ms, 95.8%). The
  chunk-shift flag was never the mechanism for
  unshifted prefixes; the default slot cache does
  it alone, and neither ub2048 nor ngram-mod
  disturbs it.
- **ubatch 2048 composes in the server, not just
  the bench:** request A's full prefill ran at
  **4,678.7 tok/s**, against 3,400 tok/s for the
  same prompt in the cache link's ub-default
  server -- **+37.6%** (782.69 ms vs 1,077.8 ms).
  Same neighborhood as the bench's ub2048 pp4096
  (4,965). Long-prompt serving prefill is where
  the ubatch win cashes out.
- Generation after the deep prompt: ~170 tok/s
  for both 48-token samples -- the known
  at-depth rate, untouched by the stack either
  way.

## Verdict

**Yes -- this is the recommended daily serving
recipe for the Q3.** Every win keeps its own
territory and none taxes another:

| Workload | Plain Vulkan server | Stacked recipe |
|---|---|---|
| Fresh chat/code decode | 194.44 | ~193 (neutral, measured) |
| Repeat-heavy session decode | 194.44 | 236-353 (battery passes; repeat-dependent) |
| Whole-file rewrites | ~180.6 (no spec) | **388.28** (2.15x, acceptance token-identical) |
| Long-prompt prefill (server) | 3,400 tok/s | **4,678.7 tok/s** (+37.6%) |
| Same-prefix follow-up | 1,077.8 ms full price | **43.81 ms** (99.5% cached, at defaults) |

The single non-composition, named plainly: ubatch
2048 does not speed up rewrites (tie at 388) --
it is a prefill-only win, and rewrites are
decode-bound with short prompts. Nothing in the
stack *hurts* anything measured: first-sight
decode is flat, acceptance is token-identical,
cache reuse is intact, host-RAM cost is unchanged,
and the machine never left the gate.

## Housekeeping

- LM Studio was a bystander throughout: verified
  empty at both gates and at the end; never
  loaded.
- Both server trees killed; final check: no
  llama-server processes, GPU at idle baseline
  (589 MB dedicated / 137 MB shared), RAM free
  21.7 GB.
- Server logs: `%TEMP%\ext-e5-A.log`,
  `%TEMP%\ext-e5-B.log` on the PC.
