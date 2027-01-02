# MoE Placement Test -- Step 2: Q3 Full-GPU Test (Bob's #1)

**Date:** Nov 28, 2026, ~10:35 PM - 11:15 PM EST
**Question (Bob's #1):** the Q4_K_M (18.63 GB) cannot fit
the 16 GB card, so every Arm 1/2 run paid the CPU split.
A Q3 build of the same model is ~13.8 GB -- the whole
model fits. What does full-GPU residency buy, and what
does the smaller quant cost in quality?
**Success bar (Bob's, Cory-approved):** decode >= 80 tok/s
AND no visible loss on coding checks.

## The file

- `Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf` from
  `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF`, downloaded
  to `~\.lmstudio\models\unsloth\
  Qwen3-Coder-30B-A3B-Instruct-GGUF\` (LM Studio has
  catalogued it as `unsloth/qwen3-coder-30b-a3b-instruct`).
- Final size **13,806,312,608 bytes**, byte-exact against
  the hub's X-Linked-Size header; curl rc=0, 180 s at
  ~87 MB/s.

## Tooling note (read before the numbers)

LM Studio's ROCm backend package ships **only
llama-server.exe** -- no llama-bench, no llama-perplexity.
The bench and perplexity numbers below therefore come
from the Cory-approved fork build already on the PC
(`D:\YourProject\moe-arm2\fork\`, build **ad46ff9**,
MSVC 19.44) on its **Vulkan** backend -- the same tool
Bob's 220 tok/s Q2_K reference used. Serving-path numbers
were additionally taken on LM Studio's ROCm vendor server
(build `1.0.0-dev`, commit 33aeb17). Every number is
labeled with the engine that produced it; the difference
turns out to be the story of this step.

## Speed: llama-bench, full GPU (fork build, Vulkan)

Command: `llama-bench -m <Q3> -ngl 99 -fa 1 -ctk q8_0
-ctv q8_0 -p 512,4096 -n 128 -d 0,8192 -r 5`
Device: `AMD Radeon RX 9070 XT (AMD proprietary driver)`.
Model as benched: 12.85 GiB, 30.53 B params.

| Test | tok/s (mean +- spread, r=5) |
|---|---|
| pp512 | 3452.76 +- 39.19 |
| pp4096 | 2830.81 +- 5.16 |
| **tg128 (decode, empty ctx)** | **200.63 +- 1.34** |
| pp512 @ d8192 | 1647.12 +- 13.67 |
| pp4096 @ d8192 | 1476.40 +- 1.77 |
| **tg128 @ d8192 (decode at depth)** | **165.91 +- 0.91** |

Memory during the bench (Windows GPU counters, sampled
throughout): **peak dedicated 15,408 MB, peak shared
100 MB** (idle baseline 1,340 / 75). **No spill** -- the
model genuinely lives in VRAM. RAM free after: 24.6 GB.
Bench wall: 49 s.

## Serving path: the ROCm ceiling (important caveat)

The same file served by LM Studio's ROCm vendor
llama-server (`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0
-c 16384 -t 12`), battery timed by server response
timings, two passes: **51.08 and 51.45 tok/s decode** --
the same ~51 ceiling as every ROCm-server run of this
model family tonight (Q4 at ngl 34: ~43; at ngl 42:
~51-55). GPU counters during that run: dedicated
15,832 MB, shared 13,538 MB, system RAM free fell to
0.2 GB (recovered to 17.2 GB after the tree was killed).

The vendor build's server log for this exact run carries
the same two lines Arm 2 recorded:

```
rocblaslt error: Cannot read "TensileLibrary_lazy_gfx1201.dat"
rocblaslt error: Could not load "TensileLibrary_lazy_gfx1201.dat"
```

Leading explanation, labeled as such: this ROCm build's
rocBLASLt cannot load its gfx1201 Tensile library and
falls back to a slow GEMM path, capping decode near
~51 tok/s no matter the placement; the Vulkan path uses
ggml's own shaders and is unaffected (200.63). The fork's
own llama-server is not a usable serving path either --
it decoded this file at 8.72 tok/s and the Q4 split at
3.85 (vs 43 on the ROCm server, same config): a fork
server-path pathology on this arch, recorded here so
nobody cites those two numbers as model speeds. The
bench numbers above are the speed of record.

**Practical consequence:** the Q3's full speed is real,
but reaching it today means serving the file through a
Vulkan llama.cpp build. Through LM Studio's ROCm
backend it would run at the same ~51 tok/s as the Q4
configs -- no better than the current setup.

## Quality (a): KL divergence vs Q4_K_M

Text: Project Gutenberg is blocked from this PC
(913-byte block page on every path) and the HF
datasets-server endpoint 404'd, so the evaluation text
is plain-text English Wikipedia extracts (MediaWiki API)
of 10 long articles -- Frankenstein; Mary Shelley;
Romanticism; Gothic fiction; Percy Bysshe Shelley;
Lord Byron; Galvanism; History of electricity;
Lake Geneva; Villa Diodati -- concatenated:
**382,765 bytes / 60,712 words**, saved at
`D:\YourProject\moe-arm2\kl-text.txt`, identical for
both runs. All a relative KL needs.

Commands (fork llama-perplexity, Vulkan):
- Base: `llama-perplexity -m <Q4_K_M> -f kl-text.txt
  --kl-divergence-base base.kld --chunks 40 -ngl 34
  -t 12` (Q4 split at ngl 34; the split does not change
  the math). Base file: 3,099,657,940 bytes at
  `D:\YourProject\moe-arm2\base.kld`.
- Compare: `llama-perplexity -m <Q3> -f kl-text.txt
  --kl-divergence-base base.kld --kl-divergence
  --chunks 40 -ngl 99 -t 12`.

| Measure | Value |
|---|---|
| Q4_K_M perplexity (base) | 9.7324 +- 0.27495 |
| Q3_K_XL perplexity | 10.0584 +- 0.2846 (**+3.3%**) |
| **Mean KL divergence** | **0.049627 +- 0.001354** |
| Median KL | 0.022210 |
| 95th / 99th pct KL | 0.166041 / 0.466466 |
| Max KL | 4.932750 |
| Same-top-token agreement | ~90.2% |

A mean KL of ~0.05 nats against the Q4 is a small
distributional shift -- the two files' next-token
distributions are close, and the perplexity cost of the
smaller quant on this text is ~3%.

## Quality (b): battery + coding tasks with pass/fail

Battery (code/math/story/chat, temp 0, 300 max tokens)
on Q3 full GPU: see the serving-path section -- 200.63
tok/s by bench is the decode figure of record; the fork
server's 8.72 and the ROCm server's ~51 are engine
artifacts, both documented above. Against the Q4 outputs
already on record (Arm 1: 30.15 LM Studio; Arm 2 best
split: 46.50 standalone), the Q3 full-GPU bench decode
is **4.3x the best Q4 split number**.

Five coding tasks, each demanding a named function in a
single code block; outputs extracted and executed
against objective unit tests (temp 0, 1000 max tokens):

| Task | Q4_K_M (fork srv) | Q3_K_XL (fork srv) | Q3_K_XL (ROCm srv) |
|---|---|---|---|
| is_palindrome | PASS | PASS | PASS |
| roman_to_int | PASS | PASS | PASS |
| fizzbuzz_list | PASS | PASS | PASS |
| flatten | PASS | PASS | PASS |
| merge_intervals | PASS | PASS | PASS |

**15/15 PASS.** On the fork server, Q3 and Q4 produced
code of identical length on 4 of 5 tasks (249 / 423 /
314 / 195 chars; merge_intervals 592 vs 588) -- at temp
0 the smaller quant is writing effectively the same code
on this set.

## Verdict against the bar

- Decode >= 80 tok/s: **200.63** at empty context,
  **165.91** at 8k depth -- 2.5x and 2.1x over the bar.
- No visible loss on coding checks: **5/5 on both
  engines**, plus mean KL 0.0496 and +3.3% perplexity
  vs the Q4.

**BAR CLEARED** -- with the serving-path caveat stated
plainly above: the number is delivered by the Vulkan
bench path. Bob's #1 is the right call on the evidence:
fitting the whole model on the card beats every split
configuration measured in Arms 1-2 by a wide margin
(200.63 vs 46.50 best split), at a quality cost that is
measurable but small. The open problem is no longer
placement; it is that Cory's daily driver (LM Studio,
ROCm backend) cannot currently serve this file faster
than ~51 tok/s, for the rocBLASLt reason documented
above.

## Method / housekeeping

- All runs: LM Studio verified empty before every load;
  the Q4_K_M was never fully offloaded (max ngl 42 in
  Step 1; ngl 34 in the KL base run); every server tree
  killed; final state verified: LM Studio running empty,
  RAM free ~25 GB, GPU counters back at idle baseline.
- Noise measure throughout = llama-bench +- spreads
  (r=5) and repeated server-timing passes; no
  pass-delta "noise band" anywhere.
- One job (the first KL3 submission) died at intake
  with zero output (Joe Link agent edge, same second
  the prefill job was completing); resubmitted as
  q3-kl3b and ran clean. No data lost.
- Working files left on the PC: the Q3 GGUF (in LM
  Studio's models folder, its permanent home),
  `D:\YourProject\moe-arm2\kl-text.txt` and
  `base.kld` (3.1 GB, reusable for future KL runs).
- Jobs: `20261128-223503-q3-download`,
  `20261128-223833-q3-bench`,
  `20261128-224031-q3-battery-coding`,
  `20261128-224118-q3-kl2` (text fetch v1, aborted),
  `20261128-224532-q3-rocm-battery`,
  `20261128-230146-q3-kl3` (died at intake),
  `20261128-230639-q3-kl3b`,
  plus Step 3 jobs listed in PREFILL-RESULTS.md.
  ("failed" labels are the known Joe Link v1.0 meta-save
  bug; outputs complete unless noted.)

## Step 3 (prefill) -- summary

Full record in
[PREFILL-RESULTS.md](sandbox://workspace/goals/moe-expert-placement-test/files/PREFILL-RESULTS.md).
Headline: at pp4096, the Q3 full-GPU config runs
2787.71 -> 3215.52 -> 3362.00 tok/s across ubatch
512/1024/2048, while the Arm B split on Q4 manages
653.05 -> 1537.48 -> 2013.43. The split's bulk
CPU->GPU expert-copy cost at 4096 is real and exactly
where Bob said it would be: ubatch size amortizes it
(3.1x from ub512 to ub2048) but never closes it -- at
its best the split reaches 60% of full-GPU prefill.
