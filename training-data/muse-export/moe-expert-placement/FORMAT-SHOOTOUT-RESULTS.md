# Format Shootout (Bob's #23): UD-IQ3_XXS vs UD-Q3_K_XL

**Date:** Nov 29, 2026, ~3:34–3:47 AM EST (overnight chain)
**Question (Bob's #23):** of the Qwen3-Coder-30B-A3B formats
that fit the 16 GB card, does the smaller UD-IQ3_XXS
(12.8 GB) decode faster than the reigning UD-Q3_K_XL
(13.8 GB) — decode speed should scale with bytes read —
and what does the extra compression cost in quality?

## The challenger file

- `Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf` from
  `unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF` (the same
  repo the Q3 came from), downloaded to
  **`D:\YourProject\moe-arm2\formats\Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf`**
  — left on disk there for Cory.
- **12,848,766,112 bytes**, byte-exact against the repo
  listing and the HEAD X-Linked-Size; SHA-256
  `d6b85d2b…62057` matches the repo LFS oid exactly.
  curl rc=0, 150 s at ~80 MB/s. Bench reads it as
  11.96 GiB, 30.53 B params, 3.0625 bpw.

## Speed: llama-bench, official Vulkan b12843

Identical protocol to the Q3_K_XL record on this build:
`llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0
-p 512,4096 -n 128 -d 0,8192 -r 5`, fresh process,
clean-machine gate passed first (LM Studio empty,
RAM free 22.1 GB, no llama processes, GPU idle baseline
589 MB dedicated / 137 MB shared).

Q3_K_XL reference figures on the same build + protocol:
knob-sweep baseline (tg128 201.04, pp4096 4,058.33) and
the depth link (tg128 @ d8192 160.59).

| Test | UD-Q3_K_XL | UD-IQ3_XXS | Delta |
|---|---|---|---|
| pp512 | — | 4537.87 ± 35.02 | — |
| pp4096 | 4,058.33 | 4050.43 ± 8.11 | −0.2% (tie) |
| **tg128 (decode, empty ctx)** | **201.04** | **190.74 ± 1.85** | **−5.1%** |
| pp512 @ d8192 | — | 2789.71 ± 21.09 | — |
| pp4096 @ d8192 | — | 2562.55 ± 15.67 | — |
| **tg128 @ d8192** | **160.59** | **159.14 ± 1.43** | −0.9% (tie) |
| Peak dedicated VRAM (bench) | 15,408 MB (fork bench) | 13,783 MB | ~1.6 GB less |
| Peak shared VRAM (bench) | 100 MB (fork bench) | 575 MB | no spill either way |

**The smaller file is not faster.** At empty context it
decodes ~5% *slower* than the Q3_K_XL despite reading
~7% fewer weight bytes per token; at 8K depth and on
prefill the two are tied. On this Vulkan build the
i-quant's codebook/grid unpack costs more than its byte
saving buys. Bob's "decode scales with bytes read"
holds only when the unpack path is equally cheap —
for IQ3_XXS vs Q3_K on gfx1201 Vulkan, it isn't.

## Quality: perplexity + KL vs Q4_K_M (fork llama-perplexity)

Same setup as the Q3 record, byte for byte: the same
`D:\YourProject\moe-arm2\kl-text.txt` (382,765 bytes of
Wikipedia extracts), the same Q4_K_M `base.kld`
(3,099,657,940 bytes, written by the Q3 run), fork
llama-perplexity `--kl-divergence --chunks 40 -ngl 99
-t 12`.

| Measure | Q4_K_M (base) | UD-Q3_K_XL | UD-IQ3_XXS |
|---|---|---|---|
| Perplexity | 9.7324 ± 0.27495 | 10.0584 ± 0.2846 | 9.7747 ± 0.2703 |
| PPL vs Q4 (within-run) | — | +3.3% | +0.63% |
| **Mean KL vs Q4** | — | **0.049627 ± 0.001354** | **0.058836 ± 0.001218** |
| Median KL | — | 0.022210 | 0.027438 |
| 95th / 99th pct KL | — | 0.166041 / 0.466466 | 0.209618 / 0.565230 |
| Max KL | — | 4.932750 | 3.901691 |
| Same-top-token agreement | — | ~90.2% | 88.5% |

A split decision on prose: IQ3_XXS's perplexity sits
*closer* to the Q4 than the Q3's did (+0.6% vs +3.3% —
the imatrix is doing real work), but its full
next-token distribution is a bit further from the Q4's
(mean KL 0.0588 vs 0.0496, same-top-token 88.5% vs
90.2%). Both effects are small; neither file is a
quality disaster or a quality win on this text.

## Quality: the 5-task coding battery (exact reuse)

The exact harness from the Q3 run (`q3-battery-coding.py`:
same prompts, same unit tests, temp 0, 1000 max tokens,
fork llama-server, `-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`),
with only the model swapped:

| Task | Q4_K_M | Q3_K_XL | IQ3_XXS |
|---|---|---|---|
| is_palindrome | PASS | PASS | PASS |
| roman_to_int | PASS | PASS | PASS |
| fizzbuzz_list | PASS | PASS | PASS |
| flatten | PASS | PASS | PASS |
| merge_intervals | PASS | PASS | PASS |

**IQ3_XXS: 5/5.** At temp 0 its code lengths match the
Q3's fork-server outputs exactly on 4 of 5 tasks
(249 / 423 / 314 / 195 chars; merge_intervals 609 vs
592) — on this set the two quants write effectively
the same code, the same finding as Q3 vs Q4 before it.
(The fork server's ~8.7 tok/s battery decode is the
known fork server-path pathology, identical for all
three files; the bench numbers above are the speed of
record.)

## Verdict

**(a) Daily coding serving: no switch.** IQ3_XXS buys
no speed — it is ~5% slower at shallow decode and tied
everywhere else — and its distribution-level quality
(KL, top-token agreement) is slightly worse than the
Q3_K_XL's, with the coding battery a dead tie at 5/5.
The Q3_K_XL keeps the crown it won in the full-GPU
test. Bob's #23 hypothesis (smaller i-quant = faster
decode on AMD) is **refuted on this build**: unpack
cost beats byte count.

**(b) The niche where IQ3_XXS wins: VRAM headroom, not
speed.** It loads ~0.9 GiB less file and peaked ~1.6 GB
lower in the bench. On a config where VRAM is the
binding constraint — a 32K+ context, or a draft model
resident alongside for speculative decoding — that
headroom could be the difference between fitting and
spilling, at a coding-quality cost this battery
couldn't detect. In the current setup (Q3 at 16K
context fits with room to spare) that niche doesn't
bite. The file stays on D: as the fallback for a
future tight-VRAM configuration; nothing about the
daily driver changes.

## Housekeeping

- All runs gated: LM Studio verified empty before
  every load; every server tree killed; final state
  verified — LM Studio running empty, no llama
  processes, RAM free 22.2 GB, GPU back at idle
  baseline (589 / 137 MB).
- The bench job's "failed" label in Joe Link is the
  known v1.0 meta-save WinError 5 quirk; its output is
  complete (bench rc=0, DONE marker printed).
- Jobs: `20261129-033438-fmt-download`,
  `20261129-033917-fmt-bench`, `20261129-034118-fmt-kl`,
  `20261129-034326-fmt-battery`.
- Left on the PC: the IQ3_XXS GGUF at
  `D:\YourProject\moe-arm2\formats\` (the deliverable),
  plus the usual working files (kl-text.txt, base.kld,
  task-*.py from the battery) in `D:\YourProject\moe-arm2\`.
