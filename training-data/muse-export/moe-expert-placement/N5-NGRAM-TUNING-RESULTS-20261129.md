# N5 — ngram-mod tuning at real sampling — Results (2026-11-29)

**Verdict: ngram-mod at its defaults wins at real sampling too, and nothing in the
tuning space beat it. The temp-0 result was not a sampling artifact.** Default
ngram-mod decoded the rewrites at **388.90 tok/s** at temp 0.7 / top-p 0.8 /
top-k 20 — the same number as temp 0 (E5 phase B: 388.28; Batch 2: ~389.6).
Capping the draft length bought much higher acceptance and *lower* speed.
The static-map variant (ngram-map-k4v alone) landed in between. Bob's keep-bar
was ≥5% over defaults on rewrites: no arm qualifies, so the stacked recipe
keeps `--spec-type ngram-mod` with default n-min/n-max.

## Method

- Server: official Vulkan b12843 `llama-server`, Qwen3-Coder-30B-A3B
  UD-Q3_K_XL, stacked-recipe base: `-c 16384 -ctk q8_0 -ctv q8_0 -t 12
  -np 1 -ngl 99 -fa 1 --ubatch-size 2048 --jinja`.
- Tasks: the exact Batch 2 / E5 phase B rewrite test — same three generated
  files (1,597 prompt tokens each), same rename-and-return prompts, 2,600 max
  tokens, ~1,600 output tokens per task.
- Sampling on every request: temperature 0.7, top-p 0.8, top-k 20
  (Cory's real settings; Batch 2 and E5 ran temperature 0).
- Four arms, each a fresh server behind a clean-machine gate (all four gates
  passed first try: LM Studio empty, RAM free 20.4–20.5 GB, GPU 624/83 MB).
  Server-reported timings only. No `GGML_VK_DISABLE_MMVQ` anywhere — the N2
  bench toggle stayed out so these stay comparable to Batch 2 / E5.
- Flag spellings verified against this build's `llama-server --help` first
  (job n5-help): `--spec-ngram-mod-n-min`, `--spec-ngram-mod-n-max` are this
  build's spellings; `--spec-type` accepts `ngram-mod` and `ngram-map-k4v`.
  Note what the knobs mean in this build: n-min/n-max are the *number of
  tokens drafted* per lookup (defaults 48/64 per Bob's spec), not the lookup
  length (that is `--spec-ngram-mod-n-match`, default 24).
- Job script: `~/workspace/joe-link/n5-ngram-tuning.py`
  (Joe Link job 20261129-124845-n5-ngram-tuning; the job's "failed" label is
  the known Joe Link v1.0 meta-save quirk — output is complete through the
  final-state block).

## Results

| Arm | Spec settings | process_batch | compute_totals | render_report | **Mean decode** | Draft accepted |
|---|---|---|---|---|---|---|
| 1 | ngram-mod, defaults | 391.46 | 388.10 | 387.15 | **388.90 tok/s** | 3,444 / 4,736 = **72.7%** |
| 2 | ngram-mod, n-min 2 / n-max 4 | 251.11 | 290.66 | 290.01 | 277.26 tok/s | 2,802 / 2,864 = **97.8%** |
| 3 | ngram-mod, n-min 3 / n-max 6 | 230.90 | 290.84 | 290.04 | 270.59 tok/s | 2,982 / 3,216 = **92.7%** |
| 4 | ngram-map-k4v alone | 298.91 | 303.89 | 350.91 | 317.90 tok/s | 3,107 / 3,708 = **83.8%** |

Prompt eval ran 4,874–5,219 tok/s across all arms (ubatch 2048, unchanged).
Shared GPU memory peaked at 412 MB in the worst arm — no spill anywhere.

## Reading

- **Sampling did not erode the win.** At Cory's real settings the default
  arm reproduces the temp-0 number almost exactly (388.90 vs 388.28 in E5),
  and its acceptance (72.7%) reproduces Batch 2's 72–74% as well. So the
  acceptance gap against IVYXON's published 86–97% is not explained by
  temperature either — it lives in the draft-length behavior (below), the
  task mix, or the card.
- **Acceptance is a dial, and turning it up costs speed.** Capping drafts at
  2–4 tokens pushed acceptance to 97.8% — IVYXON territory — and decode
  *fell* 29% to 277.26. The 3–6 cap: 92.7% acceptance, 270.59 tok/s. With
  short drafts, nearly every draft token is right, but each verification
  step yields only a few tokens, so the per-step cost dominates. The
  defaults draft long (up to 48–64 tokens); most of those tokens miss, but
  when a verbatim stretch hits, one step emits a long run — and on a
  rename-and-return task those runs are the whole game. Acceptance
  percentage is the wrong number to optimize; tokens per step is what pays.
- **The capped arms plateau at the same ~290 tok/s** on tasks 2 and 3 in
  both arms (290.66 / 290.01 and 290.84 / 290.04) — consistent with a
  step-rate ceiling once draft length is capped, whatever the cap. Task 1
  ran lower in both capped arms (251.11 / 230.90) with the map still cold.
- **ngram-map-k4v alone (317.90)** beats both capped-mod arms and loses to
  mod defaults by 18%. Its acceptance (83.8%) also sits between. As a
  standalone it is not the combo candidate Bob floated — and per this run,
  pairing it with mod would be chasing a slower arm. Not tested as a combo
  (`ngram-mod,ngram-map-k4v`) in this link; the solo numbers give no reason
  to expect the combo to beat mod defaults.
- Outputs: arms 2–4 produced byte-identical text per task; arm 1 matched on
  two tasks and differed by 2 characters on compute_totals — ordinary
  sampling branching, noted for the record only.

## Bottom line for the recipe

No change. The stacked recipe keeps `--spec-type ngram-mod` at default
n-min/n-max: **388.90 tok/s on rewrites at real sampling**, ~2.0× the plain
stacked server's fresh-prompt decode (~193–194). N5 closes: the tuning
knobs move acceptance and speed in opposite directions, and the factory
setting is already at the speed-optimal end of that trade on this card.

## PC state at end

Clean: no llama-server processes, LM Studio empty, RAM free 20.5 GB,
GPU at idle baseline (624 MB dedicated / 83 MB shared). Nothing installed,
nothing left running.

---

# Bob's exact grid — completion (2026-11-29, second pass)

**Updated verdict: the combo beats defaults, and it clears Bob's keep-bar.**
The first pass above ran the wrong variants (draft caps 2/4 and 3/6, plus
map-k4v solo). Bob's review-14 §5 N5 text actually specified n-min/n-max
**16/32**, **64/128**, and the **combo** `--spec-type ngram-mod,ngram-map-k4v`.
Run here under the identical protocol (same server, recipe base, tasks,
prompts, sampling temp 0.7 / top-p 0.8 / top-k 20, fresh gated server per
arm — all three gates passed first try: LM Studio empty, RAM free
20.4–20.5 GB, GPU 624/83 MB; server-reported timings only):

| Arm | Spec settings | process_batch | compute_totals | render_report | **Mean decode** | Draft accepted |
|---|---|---|---|---|---|---|
| 5 | ngram-mod, n-min 16 / n-max 32 | 356.29 | 354.39 | 352.77 | **354.48 tok/s** | 3,399 / 3,808 = **89.3%** |
| 6 | ngram-mod, n-min 64 / n-max 128 | 391.73 | 387.25 | 386.30 | **388.43 tok/s** | 3,468 / 6,400 = **54.2%** |
| 7 | **ngram-mod + ngram-map-k4v (combo)** | 447.82 | 443.30 | 454.21 | **448.44 tok/s** | 3,894 / 5,001 = **77.9%** |

Reference: arm 1 defaults from the first pass = **388.90 tok/s**, 72.7%
acceptance. Bob's keep-bar: ≥5% over defaults on rewrites = **408.35 tok/s**.

- **Arm 5 (16/32): −8.9% vs defaults.** Same story as the 2/4 and 3/6 caps,
  milder: acceptance climbs to 89.3% and speed falls anyway. Shorter drafts,
  more steps, less payoff per step.
- **Arm 6 (64/128): a wash (−0.1%).** Drafting up to twice as long halves
  acceptance (54.2%) and changes speed not at all — the extra draft tokens
  past ~64 are almost all misses, and they cost nothing measurable either.
  The default 48/64 window is already past the useful draft length.
- **Arm 7 (combo): +15.3% vs defaults — clears the keep-bar by 3× the
  margin.** Both speculators together beat either alone (mod defaults
  388.90; map-k4v solo 317.90) and beat them on acceptance too (77.9% vs
  72.7% / 83.8% solo map at lower speed). The two drafters evidently cover
  different stretches of the output: where the live n-gram lookup misses,
  the static map often has the continuation, and vice versa. This also
  retroactively answers the first pass's shrug — the solo numbers gave "no
  reason to expect" the combo to win; the combo won anyway. Solo arms do
  not predict the pair.
- Prompt eval stayed 4,831–5,217 tok/s across the three arms (ubatch 2048,
  unchanged). No shared-memory spill in any arm. All three arms produced
  byte-identical output per task (same output hashes across arms).
- Combo spelling: this build's `--help` documents `--spec-type` as a
  "comma-separated list of types of speculative decoding to use," and a
  test launch with `--spec-type ngram-mod,ngram-map-k4v` came up healthy
  with both speculators loaded (job n5-combo-probe). No alternate syntax
  was needed.
- Job script: `~/workspace/joe-link/n5-grid-completion.py`
  (Joe Link job 20261129-125503-n5-grid-completion; the job's "failed"
  label is the known Joe Link v1.0 meta-save quirk — output is complete
  through the final-state block).

## Updated bottom line for the recipe

**Change the recipe: `--spec-type ngram-mod,ngram-map-k4v` replaces
`--spec-type ngram-mod` for rewrite-class work — 448.44 tok/s vs 388.90
at real sampling (+15.3%).** The n-min/n-max knobs stay at defaults:
16/32 loses speed, 64/128 changes nothing. One honest caveat on Bob's
full keep condition ("≥5% better on rewrites *without hurting chat*"):
this link measured rewrites only, same as the first pass. The combo's
chat behavior is the one unmeasured piece — the prior evidence (Batch 2 /
N6: chat flat at 0.99–1.00× under ngram-mod alone, and speculative
decoding only fires when a drafter proposes) gives no mechanism for a
chat regression, but the chat arm was not re-run with the combo, so the
keep is recorded as **rewrite-proven, chat-unverified**.

## PC state at end (second pass)

Clean: no llama-server processes, LM Studio empty, RAM free 20.4 GB,
GPU at idle baseline (624 MB dedicated / 83 MB shared). Nothing installed,
nothing left running.
