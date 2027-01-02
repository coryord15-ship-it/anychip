# Extension E3: Code-Domain KL — Q3 and IQ3 vs Q4 on Code

**Date:** Nov 29, 2026, ~4:09–4:18 AM EST (overnight chain)
**Question:** every KL/perplexity number in the record so
far is on general text (Wikipedia extracts). Cory's actual
use of this model is code (Q-tip drafting). Measured on
code, how much does the UD-Q3_K_XL give up vs the Q4_K_M —
and does the UD-IQ3_XXS's general-text KL deficit
(0.0588 vs 0.0496) hold on code?

## Method — identical to the general-text record

Fork `llama-perplexity` (`D:\YourProject\moe-arm2\fork`,
build ad46ff9, Vulkan), same flags throughout:

- Base: `llama-perplexity -m <Q4_K_M> -f kl-code-text.txt
  --kl-divergence-base base-code.kld --chunks 40
  -ngl 34 -t 12` (Q4 split at ngl 34, as before; the
  split does not change the math). Fresh base written
  for the code corpus — the prose `base.kld` was not
  touched. `base-code.kld`: 3,099,657,940 bytes at
  `D:\YourProject\moe-arm2\base-code.kld`.
- Compares: `llama-perplexity -m <model>
  -f kl-code-text.txt --kl-divergence-base
  base-code.kld --kl-divergence --chunks 40 -ngl 99
  -t 12` for Q3_K_XL and IQ3_XXS.

All three runs: 40 chunks × 512 tokens evaluated,
rc=0 (walls: base 41 s, Q3 23 s, IQ3 28 s).

## Corpus

`D:\YourProject\moe-arm2\kl-code-text.txt` —
**389,680 bytes, 37 whole files** (the prose file was
382,765 bytes; same scale). Manifest with per-file
sizes and cumulative offsets:
`D:\YourProject\moe-arm2\kl-code-manifest.txt`.

Scope note: the two trees named in the brief
(gpu-driver-research, moe-arm2) hold only ~79 KB of
code between them on the PC — not enough for a
40-chunk run — so the corpus widened to all project
trees under `D:\YourProject` (Prospector, Firecut,
Logbard added). Everything included is Cory's own
project/pipeline code; venvs, site-packages, .git and
caches excluded; files over 150 KB skipped; whole
files only, no snippets, no truncation, no repeats.

Files were interleaved round-robin across the five
trees so the evaluated prefix (the first 40 chunks ≈
first ~82,000 bytes) is a representative mix, not one
project. The evaluated prefix covers manifest entries
1–10 in full plus the head of entry 11: Prospector's
`families_runs.py` (33,005 B), Logbard's `logbard.py`
and `cast.py`, Firecut's `make_icons.py` and
`campaigns.py`, gpu-driver-research's
`baseline_compare.cpp` (C++) and `tune-watcher.py`,
and the moe-arm2 battery task files — predominantly
Python with C++ present, matching the pipeline's mix.

Full manifest (order, bytes):

| # | Bytes | File |
|---|---|---|
| 1 | 2,788 | gpu-driver-research\bench\tune-watcher.py |
| 2 | 613 | moe-arm2\task-fizzbuzz_list.py |
| 3 | 33,005 | prospector\families_runs.py |
| 4 | 5,164 | Firecut\android\make_icons.py |
| 5 | 14,906 | Logbard\logbard.py |
| 6 | 4,572 | gpu-driver-research\bench\gemm\baseline_compare.cpp |
| 7 | 456 | moe-arm2\task-flatten.py |
| 8 | 1,928 | prospector\focus.py |
| 9 | 11,597 | Firecut\firecut\campaigns.py |
| 10 | 6,327 | Logbard\logbard\cast.py |
| 11 | 3,160 | gpu-driver-research\bench\gemm\bench_gemm.cpp |
| 12 | 636 | moe-arm2\task-is_palindrome.py |
| 13 | 7,751 | prospector\frankenmerge.py |
| 14 | 54,321 | Firecut\firecut\director.py |
| 15 | 46,130 | Logbard\logbard\episodes.py |
| 16 | 7,482 | gpu-driver-research\bench\gemm\overnight_sweep.cpp |
| 17 | 1,052 | moe-arm2\task-merge_intervals.py |
| 18 | 3,148 | prospector\gamebench.py |
| 19 | 40,106 | Firecut\firecut\editor.py |
| 20 | 31,185 | Logbard\logbard\miner.py |
| 21 | 6,749 | gpu-driver-research\bench\gemm\precision_test.cpp |
| 22 | 759 | moe-arm2\task-roman_to_int.py |
| 23 | 7,150 | prospector\layout.py |
| 24 | 22,284 | Firecut\firecut\judge.py |
| 25 | 3,082 | Logbard\tools\check_clip.py |
| 26 | 5,116 | gpu-driver-research\bench\gemm\region_fine.cpp |
| 27 | 613 | moe-arm2\task2-fizzbuzz_list.py |
| 28 | 14,315 | prospector\math_round.py |
| 29 | 4,935 | Firecut\firecut\kick.py |
| 30 | 16,935 | Logbard\tools\make_handmade.py |
| 31 | 5,220 | gpu-driver-research\bench\gemm\repro_selection.cpp |
| 32 | 456 | moe-arm2\task2-flatten.py |
| 33 | 7,327 | prospector\peeks.py |
| 34 | 4,816 | Firecut\firecut\names.py |
| 35 | 4,175 | gpu-driver-research\bench\gemm\rigorous_compare.cpp |
| 36 | 636 | moe-arm2\task2-is_palindrome.py |
| 37 | 5,729 | prospector\peeks_family.py |

## Results: KL and perplexity on code

| Measure | Q4_K_M (base) | UD-Q3_K_XL | UD-IQ3_XXS |
|---|---|---|---|
| Perplexity (code) | 3.7151 ± 0.0958 | 3.7408 ± 0.0968 | 3.7376 ± 0.0963 |
| PPL ratio vs Q4 | — | 1.0093 (**+0.93%**) | 1.0085 (**+0.85%**) |
| **Mean KL vs Q4** | — | **0.031099 ± 0.000913** | **0.038373 ± 0.001242** |
| Median KL | — | 0.003297 | 0.004087 |
| 95th / 99th pct KL | — | 0.135804 / 0.349817 | 0.157604 / 0.437955 |
| Max KL | — | 2.848920 | 6.238230 |
| Same-top-token | — | **94.275 ± 0.230%** | **93.373 ± 0.246%** |
| RMS Δp | — | 6.069 ± 0.166% | 6.736 ± 0.187% |

(Q4 perplexity is the base run's final estimate; the
compare runs' per-chunk mean PPL(base) was
3.706151 ± 0.095043, the denominator of the ratios.
Absolute code perplexities ~3.7 vs ~9.7 on prose are
not comparable across domains — code is simply far
more predictable to a coder model. The within-domain
ratios and KLs are the comparable figures.)

## Code vs general text, side by side

| Measure | Q3 on prose | Q3 on code | IQ3 on prose | IQ3 on code |
|---|---|---|---|---|
| Mean KL vs Q4 | 0.049627 | **0.031099** | 0.058836 | **0.038373** |
| PPL vs Q4 | +3.3% | **+0.93%** | +0.63% | +0.85% |
| Same-top-token | ~90.2% | **94.3%** | 88.5% | **93.4%** |

## Verdict

**On code, the Q3 gives up LESS than on general
text — by every measure.** Mean KL falls from 0.0496
(prose) to **0.0311** (code), a 37% smaller
distributional shift; the perplexity gap narrows from
+3.3% to +0.93%; same-top-token agreement rises from
~90.2% to 94.3%. For the workload Cory actually runs
(Q-tip code drafting), the Q3's quality cost against
the Q4 is smaller than the prose record implied.

**The IQ3's KL deficit holds on code.** Its mean KL
of **0.0384** sits the same relative distance above
the Q3's 0.0311 (+23%) as on prose (0.0588 vs 0.0496,
+19%), with lower same-top-token agreement (93.4%
vs 94.3%) and higher RMS Δp (6.74% vs 6.07%). Its
one prose advantage — nominally better perplexity
(+0.63% vs the Q3's +3.3%) — does **not** carry to
code: code perplexity is a statistical tie
(3.7376 vs 3.7408; ratios 1.0085 vs 1.0093, well
inside the ±0.004 errors). The format shootout's
split decision resolves on the domain that matters:
on code, Q3 ≥ IQ3 on distribution fidelity and tied
on perplexity. Nothing here changes the standing
verdict — Q3_K_XL keeps the crown, IQ3_XXS remains
the VRAM-headroom fallback — but the Q3's margin is
now measured on code, not inferred from prose.

## Housekeeping

- Clean-machine gate before the runs: no llama
  processes, LM Studio verified empty, GPU at idle
  baseline (589 MB dedicated / 137 MB shared), RAM
  free 22.0 GB. RAM free stayed 22.0–22.2 GB through
  all three runs; no discards, no spills.
- Final state verified: no llama processes, LM
  Studio running empty, GPU back at the identical
  idle baseline (589 / 137 MB), RAM free 22.2 GB.
- Left on the PC (reusable): `kl-code-text.txt`,
  `kl-code-manifest.txt`, and `base-code.kld`
  (3.1 GB) in `D:\YourProject\moe-arm2\`. The prose
  `kl-text.txt` / `base.kld` were not modified.
- Jobs: `20261129-040931-codekl-recon`,
  `20261129-041032-codekl-recon2`,
  `20261129-041158-codekl-corpus`,
  `20261129-041242-codekl-runs`,
  `20261129-041710-codekl-finalcheck`. (The corpus
  job carries the known Joe Link v1.0 "failed"
  meta-save label — WinError 5 on meta.json — with
  complete output and DONE marker, same quirk as
  earlier links.)
