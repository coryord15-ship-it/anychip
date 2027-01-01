# INPUT — session-9 prompt-class captures (fp8cap3 on Qwen4, jobs/capture9.py + cap9_analyse.py)

Method: fp8cap3 (session-4 capture tool + prefill stream writer) ran
Qwen4 over ten prompt classes at matched structure — human prose
(session-4 act2 capture), code, math, model-generated text, heavy
repetition, and five non-English prompts (de/fr/ja/ru/zh). Errors below
are per-tensor-scaled E4M3FN / E5M2 casts pooled over ALL captured
activation tensors (reservoir samples, energy-weighted). The pooled
E4M3 level (~0.24–0.72) is far above the ~0.026 weight-like figure
because the pool is dominated by small-magnitude tensors (router and
attention probabilities, gate outputs) living near E4M3's floor — the
class ORDER is the verdict, not the level. E5M2 sits at ~0.05 for every
class on the same pool.

- **#927 — math stresses E4M3 LESS than prose, not more.** Pooled E4M3
  error: math 0.5717 vs prose 0.6630 (code 0.6477). The amax spread
  (median log2 amax/p999 per tensor) is identical, 0.37 vs 0.37 — math's
  digit/symbol structure does not widen the ranges; its activation mass
  sits slightly higher inside the same range, where E4M3 resolves
  better. In E5M2 the two are indistinguishable (0.0535 vs 0.0524).
- **#928 — multilingual inputs do not widen the distribution; in E4M3
  they are EASIER than English.** amax spread is flat across languages
  (0.35–0.37, same as English). Pooled E4M3 error by language: Russian
  0.2363, Japanese 0.3809, Chinese 0.4060, French 0.4588, German 0.4746
  — all BELOW English prose (0.6630). E5M2 is flat (0.052–0.064) with a
  different order. The widening hypothesis fails: non-English text puts
  less activation mass in E4M3's deep-subnormal band.
- **#929 — repetition does NOT make FP8 look artificially accurate; it
  does the opposite.** The repetitive class has the HIGHEST pooled E4M3
  error of all ten classes (0.7196, vs prose 0.6630), and model-generated
  text is second (0.7048). Token diversity ranking (repet < gen < prose
  < code < math < languages) tracks the E4M3 error ranking almost
  exactly in reverse of the cell's premise: narrower, more repetitive
  inputs concentrate activations in the small-value band where E4M3 is
  weakest. A benchmark built from repetitive prompts would UNDERSTATE
  FP8 accuracy headroom needs — it makes FP8 look worse, not better.
