# N7 -- Lemonade Depth Behaviour in Real Serving: b1391 vs b1392

**Date:** Nov 29, 2026, ~12:15-12:33 PM EST
**Chain:** N-queue link N7 (Bob's review #14
section 5, order per review #15 section 2).
Subject throughout: the UD-Q3_K_XL
(`Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf`)
from LM Studio's models folder.
**Question:** the depth link found Lemonade's
bench collapse (67.88-69.75 tg128 @ 8K) only
under llama-bench's combined protocol, while
fresh bench processes degraded smoothly. Is
the collapse a real **serving** bug?
**Bob's line:** bug if decode at 8K in an
actual llama-server session < 100 tok/s.

## Verdicts, one line each

1. **NOT a serving bug -- on either build.**
   In a real llama-server session carrying one
   continuously grown conversation, decode at
   ~8.6K context is **131.94 tok/s (b1391)**
   and **131.11 tok/s (b1392)** -- ~31% above
   Bob's 100 tok/s line, nowhere near the
   68-70 of the bench collapse. At ~14.7K it
   is 117.78 / 115.31. The degradation in
   serving is smooth and monotone, tracking
   the fresh-process bench curve minus the
   usual server tax. The collapse is a
   llama-bench combined-protocol artifact
   (a memory-state effect inside one bench
   process), not a serving hazard.
2. **b1392 exists, was checksum-verified, and
   changes nothing.** Published
   2026-11-29T14:25:00Z (9:25 AM EST, exactly
   as Bob reported); zip SHA-256 matched the
   release's own checksums.txt before use.
   In serving it is indistinguishable from
   b1391 at shallow depth and ~2% lower at
   the deepest turns (near the noise floor).
   There was nothing for it to fix.
3. **Nothing to file.** Review #14 held this
   item "not ready, needs N7." N7's answer:
   no serving bug exists, so no Lemonade /
   llama.cpp filing is warranted.

## Builds under test

| Build | Source | Version (server --version) |
|---|---|---|
| b1391 | on box from Batch 2 (`D:\YourProject\moe-arm2\lemonade-b1391\build\llama-server.exe`) | 1.1.0-dev, build 12837, commit 3cadf644b, Clang 24.0.0 |
| b1392 | downloaded this link into `D:\YourProject\moe-arm2\lemonade-b1392\build\llama-server.exe` | 1.1.0-dev, build 12845, commit b80ec40d0, Clang 24.0.0 |

### b1392 acquisition + verification

- Release `b1392` in
  `lemonade-sdk/llamacpp-rocm`, published
  **2026-11-29T14:25:00Z**; asset
  `llama-b1392-windows-rocm-gfx120X-x64.zip`
  (697,731,865 bytes) plus `checksums.txt`.
- **SHA-256 verified before use:**
  checksums.txt entry
  `66adfa0713b879996557cbcd0b6387dbed6f5717cbea154c6a3e80244e74bdae`;
  computed hash of the downloaded zip
  identical -- **MATCH**. (Bob could not
  re-confirm the release from his side; it
  is confirmed here from the release data.)
- Extracted to `lemonade-b1392\build\`;
  the tree stays on the PC, like b1391's.

## Method

Per build, one fresh `llama-server` process,
flags identical to E2:

`llama-server.exe -m <Q3> --host 127.0.0.1 --port 18099 -c 16384 -t 12 -np 1 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`

One unscored warmup ("Say OK."), then **one
continuous chat conversation**: 12 turns,
each user turn ~1,300 fresh tokens of filler
record text (server-tokenized to size) plus a
one-sentence summary request, temp 0,
max_tokens 150 (replies ended on EOS at
55-88 tokens). The full message list is
resent each turn, as a real client does; the
server is **never restarted between depths**.
Depth for a turn = cumulative KV context at
decode start (running sum of server-reported
`prompt_n` + `predicted_n`); all rates are
from the responses' server `timings` blocks.
GPU dedicated/shared and free RAM sampled
after every turn.

**Clean-machine gate** before each server
start: LM Studio empty, RAM free > 8 GB
(20.2-20.5 GB at every launch), GPU at idle
baseline (624 MB dedicated / 83 MB shared),
no llama processes. All gates PASS, first
attempt, for the runs below.

**Mid-run trip note (read before the discard
log):** the first serving job (4 attempts,
both builds) was discarded by a mid-run RAM
trip borrowed from E2 (free RAM < 8 GB).
Investigation: the pre-launch gate passed at
20.2-20.5 GB free, and loading the Lemonade
server itself consumes a static ~13.1 GB of
host RAM, landing at 7.0-7.4 GB free **before
turn 1 and flat thereafter** -- the identical
delta to E2's clean run (22.0 -> 8.9 GB on
that night's higher baseline). The low level
is the server's own static footprint, not a
mid-run change, exhaustion, or spill (shared
GPU sat at 196-206 MB throughout). The trip
was re-aimed at what the gate discipline
actually guards -- shared GPU > 1,500 MB,
free RAM < 5 GB, or free RAM falling > 1.5 GB
below the post-load reading -- and the
conversation rerun clean on attempt 1 for
both builds. The discarded attempts' only
scored turn (turn 1: 154.47-154.61 tok/s
across both builds) matches the kept runs'
turn 1 (154.85-155.70), so the discard cost
no information.

## Results -- b1391 (12-turn conversation)

Loaded: GPU 14,838 ded / 196 shared MB;
RAM free 7.1 GB, flat 7.0 GB all turns.
GPU dedicated flat 14,998 MB, shared flat
206 MB, every turn -- no growth toward the
15,630 MB peak the bench-collapse process
hit in the depth link.

| Turn | Depth (tok) | Prompt_n | Prompt tok/s | Pred_n | Decode tok/s |
|---|---|---|---|---|---|
| 1 | 1,212 | 1,212 | 3,955.0 | 72 | 154.85 |
| 2 | 2,401 | 1,117 | 4,055.3 | 70 | 151.02 |
| 3 | 3,688 | 1,217 | 3,935.8 | 55 | 147.58 |
| 4 | 4,860 | 1,117 | 3,628.4 | 64 | 143.86 |
| 5 | 6,141 | 1,217 | 3,460.9 | 56 | 137.59 |
| 6 | 7,314 | 1,117 | 3,285.0 | 67 | 135.16 |
| 7 | 8,598 | 1,217 | 3,224.0 | 58 | **131.94** |
| 8 | 9,773 | 1,117 | 3,011.7 | 71 | 129.30 |
| 9 | 11,061 | 1,217 | 2,925.8 | 58 | 125.78 |
| 10 | 12,239 | 1,120 | 2,790.3 | 75 | 123.46 |
| 11 | 13,534 | 1,220 | 2,647.5 | 60 | 119.21 |
| 12 | 14,714 | 1,120 | 2,546.7 | 79 | **117.78** |

## Results -- b1392 (12-turn conversation)

Loaded: GPU 14,838 ded / 195 shared MB;
RAM free 7.1 GB, flat 7.0 GB all turns.
GPU dedicated flat 14,998 MB, shared flat
206 MB, every turn.

| Turn | Depth (tok) | Prompt_n | Prompt tok/s | Pred_n | Decode tok/s |
|---|---|---|---|---|---|
| 1 | 1,212 | 1,212 | 3,981.9 | 72 | 155.70 |
| 2 | 2,401 | 1,117 | 4,053.6 | 68 | 151.23 |
| 3 | 3,686 | 1,217 | 3,913.6 | 60 | 146.11 |
| 4 | 4,863 | 1,217 | 3,645.9 | 73 | 141.86 |
| 5 | 6,153 | 1,217 | 3,485.6 | 59 | 137.86 |
| 6 | 7,329 | 1,117 | 3,292.6 | 76 | 134.88 |
| 7 | 8,622 | 1,217 | 3,202.6 | 63 | **131.11** |
| 8 | 9,802 | 1,117 | 3,026.2 | 80 | 127.63 |
| 9 | 11,099 | 1,217 | 2,899.3 | 63 | 124.24 |
| 10 | 12,282 | 1,120 | 2,771.9 | 84 | 121.19 |
| 11 | 13,586 | 1,220 | 2,650.5 | 65 | 117.83 |
| 12 | 14,771 | 1,120 | 2,541.4 | 88 | **115.31** |

## Checkpoints vs Bob's line

Nearest measured turns; linear interpolations
to exactly 8,192 / 14,336 in parentheses.

| Checkpoint | b1391 | b1392 | Bob's bug line |
|---|---|---|---|
| ~8K decode | **131.94** @ 8,598 (interp ~133.0) | **131.11** @ 8,622 (interp ~132.4) | < 100 = bug |
| ~14K decode | **117.78** @ 14,714 (interp ~118.2) | **115.31** @ 14,771 (interp ~116.2) | -- |

Both builds clear the line by ~31% at 8K.
A repeat 10-turn run of the same protocol
earlier in the link agreed turn-by-turn
within ~0.5 tok/s (b1391 turn 7: 132.50;
b1392 turn 7: 131.64), so these are not
one-off readings.

## Reading, against the record

- **Serving tracks the fresh-process bench
  curve, not the collapse.** Bench tg128 in
  fresh processes (depth link): 172.90 /
  136.07 / 115.60 at depths 0 / 8K / 16K.
  Serving today: ~155 at 1.2K, ~132 at 8.6K,
  ~118 at 14.7K -- the same smooth slope,
  shifted down by the usual ~6 tok/s server
  tax plus the deeper checkpoints. There is
  no cliff anywhere in the session.
- **The collapse needs the bench's combined
  protocol.** In the depth link it reproduced
  (69.75) only in a single llama-bench process
  that had already run the big prefill arms
  and peaked at 15,630 MB dedicated. In
  serving, the process sits at a flat
  14,998 MB dedicated / 206 MB shared for the
  whole conversation, RAM flat -- the
  pressured state never forms, and neither
  does the collapse. Finding 13 of review
  #14 is therefore closed: real in
  llama-bench, **not a serving bug**.
- **Prompt-eval also degrades smoothly**
  (~3,950-3,980 -> ~2,540 tok/s across the
  conversation on both builds) as each turn's
  new tokens attend over the growing cache.
  No anomaly; noted for the record.
- **b1391 vs b1392:** identical within noise
  through ~11K; b1392 reads ~2% lower on the
  last two turns (115.31 vs 117.78 at
  ~14.7K). That is marginally outside the
  +-0.7% ROCm server noise floor but far too
  small to act on, and it is not a fix --
  there was no serving defect to fix. The
  daily-driver note stands unchanged:
  Lemonade remains the only measured 32K
  fit, and a fresh server per long session
  is no longer needed on depth grounds --
  this session ran to 14.7K in one process
  with no cliff. (The 32K context case
  itself was not re-run here; -c was 16384
  per Bob's spec.)

## Gate log (summary)

| Arm | Gate result |
|---|---|
| Recon (releases) | API from PC; b1392 confirmed published 2026-11-29T14:25:00Z |
| b1392 download | SHA-256 MATCH vs release checksums.txt before extraction |
| Serving job 1 (both builds, 2 attempts each) | Gates PASS (20.2-20.5 GB free); all 4 attempts DISCARDED by the static-level RAM trip -- see trip note; no numbers kept |
| Serving job 2 (10-turn, both builds) | PASS attempt 1, no trips; superseded by job 3 for the 14K checkpoint |
| Serving job 3 (12-turn, both builds) | PASS attempt 1, no trips; GPU 14,998/206 flat, RAM 7.0 flat, all turns |
| Final check | no llama procs; LM empty; RAM free 20.2 GB; GPU 624/83 MB (idle baseline) |

## Housekeeping / final state

- LM Studio was never loaded or reconfigured;
  final check confirms it running with **no
  models loaded**.
- No llama-server processes remain; GPU back
  at idle baseline (**624 MB dedicated /
  83 MB shared**), RAM free 20.2 GB.
- One deliberate addition to the PC: the
  checksum-verified Lemonade b1392 tree at
  `D:\YourProject\moe-arm2\lemonade-b1392\`
  (zip + checksums.txt + extracted `build\`),
  alongside the existing b1391 tree.
  Nothing else installed or removed.
- Jobs: `20261129-121500-n7-recon`,
  `20261129-121601-n7-recon2`,
  `20261129-121650-n7-download-b1392`,
  `20261129-121847-n7-serving`,
  `20261129-122320-n7-serving2`,
  `20261129-123041-n7-serving3`.
  ("failed" labels on two jobs are the known
  Joe Link v1.0 meta-save bug; every job's
  output is complete and ends with its DONE
  marker.)
