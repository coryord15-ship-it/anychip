# Confirm Runs -- Bob Review #16, Points 1-3

**Date:** Nov 29, 2026, ~1:28-1:36 PM EST
**Chain:** Bob's review #16 ("Where I'd push"),
run on Cory's approval. Both confirms ran
back to back on Cory's PC via Joe Link, each
behind its own clean-machine gate.
**Jobs:** `20261129-132758-confirm1-32k`,
`20261129-133219-confirm1-displays`,
`20261129-133317-confirm1-displays2` (its
"failed" label is the known Joe Link v1.0
meta-save WinError 5; output complete, DONE
marker present), `20261129-133415-confirm2-server`.
Subject throughout: the UD-Q3_K_XL
(`Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf`)
on the official Vulkan b12843 binaries.

## Verdicts, one line each

1. **Confirm 1: Vulkan TAKES 32K.** In a real
   server session grown to 29.6K tokens,
   decode never came near Bob's 100 tok/s
   line -- the deepest turn (29,605) decoded
   at **116.96 tok/s**, the >=24K minimum was
   116.96, and the decline is the smooth
   depth slope, no cliff, no time-slide.
   Peak shared GPU memory was **277 MB** --
   the ~1.1 GB shared allocation from N4's
   bench **does not occur in serving at all**.
2. **Bob's side question: all three monitors
   are on the RX 9070 XT.** PnP parentage is
   definitive (every live monitor's parent is
   the 9070 XT, PCI DEV_7550). The Ryzen iGPU
   sits in PnP status **Error** and drives
   nothing, so "move the monitors to the
   iGPU" is not currently available -- and
   Confirm 1 shows it isn't needed: shared
   stayed at 277 MB with the monitors exactly
   where they are. The 1.1 GB is a
   llama-bench-protocol phenomenon, not a
   display tax.
3. **Confirm 2: the +3% does NOT hold in the
   server.** The N6 loop replay on the
   combined server (MMVQ toggle + spec combo)
   decoded at **183.36 tok/s** vs N6's
   192.88 -- about 5% *lower*, not 3% higher.
   Per Bob's line, the toggle does **not**
   go into the recipe.
4. **Confirm 2: the combo does NOT hurt
   chat.** First-sight battery prompts
   decoded at 189.38-191.95 tok/s, within
   ~1% of E5's first-sight 192.33-192.88 and
   the plain server's 194.44. N5's
   "chat-unverified" caveat is settled: the
   combo is chat-safe. (Its repeat-replay is
   stronger than mod-only's on code/math and
   weaker on chat -- see the battery
   decomposition; the grand means of both
   runs are repeat artifacts and should not
   be quoted as chat speed.)

---

## Confirm 1 -- 32K in real serving (Bob point 1)

### Method

One fresh b12843 `llama-server`, N4's
variant A flags:

`llama-server.exe -m <Q3> --host 127.0.0.1 --port 18099 -c 32768 -t 12 -np 1 -ngl 99 -fa 1 -ctk q8_0 -ctv q4_0 --ubatch-size 2048`

One unscored warmup ("Say OK."), then **one
continuous conversation** grown turn by turn,
N7's exact method: each user turn ~1,300
fresh tokens of server-tokenized filler text
plus a one-sentence summary request, temp 0,
max_tokens 150, full history resent each
turn, server never restarted. Depth = the
running sum of server-reported `prompt_n` +
`predicted_n` (the context at decode start);
all rates are from the responses' server
`timings` blocks. GPU dedicated/shared and
free RAM sampled after every turn. Growth
stopped at ctx 29,682 (>= the 29,500 target)
after turn 24, depth 29,605 at the last
decode.

**Gate:** PASS on attempt 1 -- LM Studio
empty, RAM free 20.5 GB, GPU 624 MB
dedicated / 83 MB shared (idle baseline), no
llama processes. **Discard rule** (N7's
re-aimed rule, shared threshold widened to
2,500 MB because the shared allocation is
the phenomenon under observation): shared
ballooning past 2,500 MB, free RAM < 5 GB,
or free RAM falling > 1.5 GB below the
post-load reading. **No trip fired; the run
was kept on attempt 1.** Post-load state:
GPU 15,476 ded / 276 shared MB, RAM free
7.3 GB (the server's static host footprint,
flat all session -- the same ~13 GB delta
E2/N6/N7 recorded).

### Results -- the 24-turn conversation

Loaded: GPU 15,476 ded / 276 shared MB.
Dedicated then sat at **15,549 MB** and
shared at **276-277 MB for every one of the
24 turns** -- flat, no growth with depth.

| Turn | Depth (tok) | Prompt_n | Prompt tok/s | Pred_n | Decode tok/s |
|---|---|---|---|---|---|
| 1 | 1,212 | 1,212 | 3,187.6 | 75 | 181.67 |
| 2 | 2,404 | 1,117 | 3,910.5 | 70 | 176.74 |
| 3 | 3,691 | 1,217 | 3,292.1 | 56 | 172.18 |
| 4 | 4,864 | 1,117 | 2,849.0 | 70 | 168.59 |
| 5 | 6,151 | 1,217 | 2,514.9 | 58 | 163.58 |
| 6 | 7,326 | 1,117 | 2,242.7 | 70 | 162.49 |
| 7 | 8,613 | 1,217 | 2,015.2 | 60 | 158.53 |
| 8 | 9,790 | 1,117 | 1,846.6 | 74 | 156.41 |
| 9 | 11,081 | 1,217 | 1,682.4 | 60 | 151.53 |
| 10 | 12,261 | 1,120 | 1,572.1 | 75 | 149.55 |
| 11 | 13,556 | 1,220 | 1,440.8 | 62 | 146.63 |
| 12 | 14,738 | 1,120 | 1,360.7 | 76 | 144.66 |
| 13 | 16,034 | 1,220 | 1,264.6 | 63 | 143.04 |
| 14 | 17,217 | 1,120 | 1,200.3 | 76 | 139.82 |
| 15 | 18,513 | 1,220 | 1,119.1 | 62 | 135.97 |
| 16 | 19,695 | 1,120 | 1,038.1 | 76 | 136.21 |
| 17 | 20,991 | 1,220 | 947.3 | 62 | 132.55 |
| 18 | 22,173 | 1,120 | 934.7 | 76 | 133.08 |
| 19 | 23,469 | 1,220 | 870.2 | 61 | 127.49 |
| 20 | 24,650 | 1,120 | 874.5 | 75 | 125.12 |
| 21 | 25,945 | 1,220 | 825.5 | 62 | 124.44 |
| 22 | 27,127 | 1,120 | 804.7 | 76 | 121.00 |
| 23 | 28,423 | 1,220 | 763.9 | 62 | 120.16 |
| 24 | 29,605 | 1,120 | 741.9 | 77 | **116.96** |

**Peak GPU for the session: 15,549 MB
dedicated / 277 MB shared.**

### Against Bob's line

| Checkpoint | Decode | Bob's line |
|---|---|---|
| ~8K (turn 7, depth 8,613) | 158.53 | > 100 |
| ~16K (turn 13, depth 16,034) | 143.04 | > 100 |
| ~24K (turn 20, depth 24,650) | 125.12 | > 100 |
| ~30K (turn 24, depth 29,605) | **116.96** | > 100, no slide |

- **Speed leg: PASS, with margin.** The
  minimum decode anywhere in the session is
  the deepest turn's 116.96 -- 17% above the
  line. The curve is the same smooth,
  monotone depth slope N7 traced to 14.7K on
  Lemonade, extended: no cliff at any depth,
  and no time-slide (turns at like depths
  read alike; the decline tracks depth, not
  elapsed time). Cross-check: N10's b12843
  bench tg128 at 32K depth for q8_0/q8_0 was
  118.48; this serving run's 116.96 at 29.6K
  on the lighter q4_0 V cache sits right on
  the bench curve minus the usual server
  tax. Serving tracks bench, as in N7.
- **Memory leg: the bench phenomenon does
  not reproduce in serving.** N4's bench
  arms peaked at 1,132-1,156 MB shared. The
  serving process never exceeded **277 MB**
  shared in 24 turns to ~30K, with dedicated
  flat at 15,549 MB (of 16,304). Whatever
  llama-bench allocates at 32K depth, a real
  server session does not. Even against
  Bob's original < 250 MB formulation this
  is 277 MB -- marginally over the letter,
  nowhere near the 1.1 GB that motivated it,
  and review #16 already reframed the rule
  as a stand-in for "spill hurts speed,"
  which is now directly measured as false.
- **Verdict: Vulkan takes 32K.** Per Bob's
  conditional, Lemonade is no longer needed
  for daily use; the 32K form of the recipe
  is the stacked server at `-c 32768
  -ctv q4_0` (this confirm ran variant A
  without the spec combo / MMVQ env, which
  Confirm 2 shows are not recipe items at
  16K anyway -- see below).
- **Honest caveat -- prefill at depth is
  slow.** Prompt-eval fell from ~3,900 tok/s
  at turn 2 to **741.9 tok/s** at turn 24:
  each late turn's ~1,150 new tokens cost
  ~1.5 s of prompt processing as they attend
  over the ~29K cache. Decode was Bob's
  criterion and it passes; anyone growing a
  30K conversation turn by turn will feel
  the prompt side, not the decode side.

### The monitor side question

Asked: are the three monitors on the RX
9070 XT or the Ryzen iGPU -- and would
moving them shrink the shared allocation?

Method note: the first enumeration attempt
(`EnumDisplayDevices` via P/Invoke) died on
the PowerShell `$var:` parse trap in one
job and returned empty from Joe Link's
non-interactive session in the next, so the
mapping was settled by **PnP parentage**
(`DEVPKEY_Device_Parent` per monitor), which
is session-independent, cross-checked with
`WmiMonitorID` (three monitors, all
`active=True`) and `Win32_VideoController`.
No display settings were changed.

**The three live monitors (PnP status OK),
and their parents:**

| Monitor | PnP instance | Parent adapter |
|---|---|---|
| Samsung Odyssey G50F | DISPLAY\SAM79E0\...UID264 | PCI VEN_1002 **DEV_7550** |
| CR270C | DISPLAY\HGC2700\...UID260 | PCI VEN_1002 **DEV_7550** |
| Dell E2318HX | DISPLAY\DELF097\...UID268 | PCI VEN_1002 **DEV_7550** |

DEV_7550 is the **AMD Radeon RX 9070 XT**
(Display-class device, status OK, driver
32.0.32029.2010, active 2560x1440 mode).
The Ryzen iGPU, **AMD Radeon(TM) Graphics**
(DEV_13C0), reports **status Error** in both
`Win32_VideoController` and the Display
device class, and parents no live monitor.
(The remaining monitor nodes in the PnP
tree are `Unknown` ghosts from a previous
RX 5700 XT and the basic display driver.)

**Answer:** all three displays hang off the
9070 XT today; the iGPU cannot take them
without first fixing its error state. And
the premise is moot for serving: with the
monitors on the 9070 XT, the 32K serving
session peaked at 277 MB shared. The ~1.1 GB
shared figure lives in llama-bench's
protocol, not in the desktop. No monitor
move is needed, and none was made.

---

## Confirm 2 -- MMVQ toggle + combo, in the server (Bob points 2+3)

### Method

One fresh b12843 `llama-server`, the stacked
recipe with **both** of Bob's changes riding
together, by his design:

`llama-server.exe -m <Q3> --host 127.0.0.1 --port 18099 -c 16384 -ctk q8_0 -ctv q8_0 -t 12 -np 1 -ngl 99 -fa 1 --ubatch-size 2048 --spec-type ngram-mod,ngram-map-k4v --jinja`

with **`GGML_VK_DISABLE_MMVQ=1`** set in the
server process's environment (all other
`GGML_VK_*` stripped). Because the toggle
and the combo ride together in this one
server, **no gain or loss measured here can
be split between them from this run alone**
-- that was Bob's design and it is stated
plainly so nobody over-reads the result.

On this one server, back to back:

- **(a) The N6 replay, exactly as N6 ran
  it** -- the same 5 constructed turns
  (real `joe_link.py` + `knob-sweep.py`
  files, constructed tool payloads), same
  sampling (temp 0.7 / top-p 0.8 / top-k
  20, max 500 tok), one conversation, full
  history resent each turn. Baseline: N6's
  **192.88 tok/s** session figure.
- **(b) The matched chat battery, exact E5
  phase A1 method** -- warmup (code prompt,
  unscored) + 2 passes over the 4 prompts,
  temp 0, 300 tok. Baselines: E5's stacked
  battery (pass means 236.46 / 353.28, grand
  294.87 -- repeat-heavy by design) with its
  honest decomposition, first-sight prompts
  at 192.33-192.88; plain-server reference
  **194.44**.

**Gate:** PASS before launch -- LM Studio
empty, RAM free 20.5 GB, GPU 624 / 84 MB.
Loaded: 14,978 ded / 213 shared MB, RAM free
7.4 GB.

**Trip-flag note (same as N6, reported not
buried):** the job's in-run flag (free RAM
< 8 GB) fired after every turn, on the
server's static ~13 GB host footprint --
post-load free RAM sat at 7.3-7.4 GB, flat,
exactly as in N6. During the battery it
read 6.7 GB (the server's own caches grown
by the battery's repeats). Shared GPU never
exceeded 241 MB during the loop or 529 MB
during the battery -- no spill, no external
pressure, and no decode slide attributable
to machine state. The pre-load gate -- the
gate's actual definition -- passed clean,
and the numbers below are kept on the same
basis N6's were.

### (a) The loop replay

A measurement note first: this build's
`timings` reported `prompt_n` as the
*processed* count (N6's run reported the
*presented* count), so the presented and
cache figures below are recomputed as
presented = prompt_n + cache_n. Processed
totals are identical to N6's (4,078) by
construction; replies differ (temp 0.7), so
per-turn mixes differ slightly -- this is a
session measurement, as N6's was.

| Turn | Presented | Cached | Processed | Decode tok | Decode tok/s | Draft acc. |
|---|---|---|---|---|---|---|
| 1 analyze-client | 948 | 0 | 948 | 442 | 179.18 | -- |
| 2 diagnose-status | 1,618 | 1,389 | 229 | 280 | 179.64 | 20/96 (21%) |
| 3 write-helper | 4,532 | 1,897 | 2,635 | 282 | 160.51 | 24/192 (13%) |
| 4 fix-traceback | 4,995 | 4,813 | 182 | 348 | 226.31 | 120/144 (83%) |
| 5 summarize | 5,426 | 5,342 | 84 | 170 | 168.57 | -- |
| **Session** | **17,519** | **13,441 (76.7%)** | **4,078** | **1,522** | **183.36** | -- |

**Session figure: 183.36 tok/s (1,522
tokens in 8,300.8 ms of generation) vs
N6's 192.88 -- 4.9% LOWER.** The prompt
side is unchanged (1,143.6 ms of prompt
processing; 76.7% of presented tokens
served from cache, vs N6's 76.6%). Four of
five turns read lower than their N6
counterparts; the exception pattern is the
same (turn 4's context-reusing reply is the
fast one in both runs, 226.31 vs 249.40).
Draft acceptance on the fresh-work turns
was poor (21% and 13% on turns 2-3, vs 47%
for ngram-mod alone on N6's turn 2) --
consistent with the combo's second drafter
spending verification on drafts fresh agent
text doesn't take -- but per the design
note, that observation cannot be separated
from the MMVQ toggle's own server effect.

**Verdict (Bob's line: "+3% holds in the
server -> it goes in"): it does not hold.**
There is no +3% anywhere in this run --
not in the loop (-4.9%) and not on
first-sight battery prompts (below). The
bench's +3.06% tg128 (N2) does not survive
contact with the server, so
**`GGML_VK_DISABLE_MMVQ` does not go into
the recipe.** The bench finding itself
(both toggles beating auto, twice,
reversed) stands as measured; its serving
value does not. If Bob wants the two
changes separated, that is one more
20-minute run (toggle-only server, same
protocol) -- not run here, because Bob's
confirm as specified rode them together
and the combined answer already fails his
keep-line.

### (b) The chat battery

| Pass | code | math | story | chat | Mean |
|---|---|---|---|---|---|
| warmup | 191.16 | -- | -- | -- | -- |
| 1 | 627.86 | 189.38 | 191.95 | 191.82 | **300.25** |
| 2 | 638.33 | 639.87 | 227.80 | 209.97 | **428.99** |

**Grand mean as measured: 364.62 tok/s**
(E5: 294.87). Read in two parts, exactly as
E5 taught:

- **First-sight prompts: the combo is
  neutral on fresh chat.** Pass 1's three
  never-seen prompts decoded at **189.38 /
  191.95 / 191.82** -- against E5's
  first-sight 192.33 / 192.88 / 192.87 and
  the plain server's 194.44, that is
  -0.5% to -1.6%, inside the noise floor
  (the matched test's own pass-to-pass
  spread). **The combo does not hurt chat.**
  N5's "chat-unverified" caveat is settled.
  (Also visible here: no +3% MMVQ gain on
  fresh decode either -- the fresh numbers
  sit a hair *below* the no-toggle runs,
  not above.)
- **Repeat-sight prompts: the combo
  replays harder than mod alone -- where
  the answer is replayable.** Pass 1 code
  (a verbatim repeat of the warmup) hit
  627.86 with drafts 256/256 accepted (E5:
  367.78); pass 2 math hit 639.87 with
  257/292 accepted (E5: 273.49) -- the
  static-map drafter holds whole prior
  generations and replays them. Pass 2
  story (227.80 vs 213.02) also improved.
  Pass 2 chat went the other way (209.97
  vs 272.05; drafts only 63/256 accepted)
  -- the combo's drafts fit that answer
  worse than mod-only's did. Net: the grand
  mean rises (364.62 vs 294.87) on the
  strength of code/math replay, but both
  grand means are repeat artifacts; the
  quotable chat figures remain the
  first-sight ~190 and the plain ~194.

**Verdict (Bob's point 3): the battery
settles the caveat -- the combo does not
hurt chat.** Combined with N5 (+15.3% on
rewrites at real sampling, 3x the keep-bar)
the combo's recipe place stands on both
workloads it was questioned on.

---

## What this does to the recipe

Bob's post-confirm recipe was conditional;
the conditions resolved as follows:

- `GGML_VK_DISABLE_MMVQ=1` -- **OUT.** The
  +3% did not hold in the server (Confirm
  2a). The recipe does not take the env
  toggle.
- `--spec-type ngram-mod,ngram-map-k4v` --
  **stays IN** (from N5), now with the chat
  caveat closed (Confirm 2b).
- 32K form `-c 32768 -ctv q4_0` -- **IN**
  (Confirm 1). Vulkan owns 32K in serving;
  Lemonade is no longer needed for daily
  use.

Net daily recipe, unchanged from E5 except
for the combo N5 already added:

`llama-server -m <Q3> -c 16384 -ctk q8_0 -ctv q8_0 -fa 1 --ubatch-size 2048 --spec-type ngram-mod,ngram-map-k4v --jinja`

and for 32K sessions, the same at
`-c 32768 -ctv q4_0`.

## Housekeeping / final state

- Both servers killed at the end of their
  phases; final check after Confirm 2: no
  llama processes, LM Studio running with
  **no models loaded** (untouched
  throughout), RAM free 20.5 GB, GPU back at
  idle baseline (**624 MB dedicated /
  83 MB shared**). Confirm 1's own final
  check read identically.
- Nothing installed, downloaded, or
  reconfigured on the PC. Display settings
  were only read, never changed.
- Server logs on the PC: `%TEMP%\confirm1-32k-a1.log`,
  `%TEMP%\confirm2-server.log`. Job scripts:
  `~/workspace/joe-link/confirm1-32k.py`,
  `confirm1-displays.py`, `confirm1-displays2.py`,
  `confirm2-server.py`.
