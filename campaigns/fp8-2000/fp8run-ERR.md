# FP8-2000 — ERR family (#731–850), session 7, Jan 1, 2027

Methods: exact-reference statistics on the VM (numpy + fp8bulk, float64
references; jobs/err_stats1.py, err_stats2.py, err_stats3.py) and GPU/model
legs on the PC (torch 2.11.0+rocm7.2 `_scaled_mm`, a Triton FP8 kernel, real
Glimmer layer weights via a direct-seek safetensors reader; jobs/
err_gpu_model.py, err_patch.py, err_789.py). Standard cell unless noted:
256×512×256 Gaussian GEMM, per-tensor amax scaling, e4m3fn.

**The family headline:** FP8 GEMM error is boring in the best way — it is
additive, unbiased, Gaussian-shaped, and independent almost everywhere you
look: excess kurtosis 0.04, skew ~0, bias indistinguishable from zero,
correlations across channels/rows/positions/heads/batch-elements all
|ρ| ≤ 0.01, error variance independent of output magnitude, and the two
GPU lanes produce the *identical* error (cross-lane ρ = 1.000000) because
the error is storage quantisation, not kernel arithmetic. Everything
interesting lives at the boundaries the format forces on you: relative
error explodes only where outputs cancel toward zero (sign flips exist
only in the smallest magnitude octile), a DC offset manufactures bias
and 6× error, a calibration-domain mismatch costs 5.4×, an outlier row
can capture the shared scale and build an 842× tail, and rare inputs
carry 6× the error of typical ones. Downstream, flips are a pure margin
story and softmax contracts logit error by ~100×.

### #731
**Q:** How heavy is the FP8 e4m3 error tail, measuring the maximum and the ninety-ninth percentile error against the mean on the same outputs, with the verdict being the tail-to-mean ratio?
**Verdict:** Light — exactly Gaussian-weight. max/mean|err| = 5.51,
p99/mean = 3.27, p999/mean = 4.20 (65,536 outputs). A Gaussian sample of
this size predicts max/mean ≈ 5.5; the FP8 error tail is the sampling
tail of a normal distribution, nothing heavier.

### #732
**Q:** How heavy is the FP8 e5m2 error tail on the same outputs used for e4m3, with the verdict being which format carries the worse tail relative to its own mean?
**Verdict:** e5m2, slightly. max/mean = 6.00 (e5m2) vs 5.51 (e4m3);
p99/mean 3.24 vs 3.27 (a wash); p999/mean 4.11 vs 4.20. e5m2's absolute
error is 2× e4m3's (mean 0.375 vs 0.189), and its *relative* tail is
heavier only at the single-max statistic.

### #733
**Q:** Is FP8 e4m3 error systematically biased, measuring mean signed error across many outputs, with the verdict being whether the bias is distinguishable from zero?
**Verdict:** No. Mean signed error −0.000154 with standard error 0.000926
(t = −0.17) — indistinguishable from zero, and 1,200× smaller than the
mean absolute error.

### #734
**Q:** Is FP8 e5m2 error systematically biased in the opposite direction or the same direction as e4m3, with the verdict being the signed bias of each format side by side?
**Verdict:** Neither — both are zero. e4m3: −0.000154 (t = −0.17);
e5m2: −0.000153 (t = −0.08). Same sign, same magnitude, both noise.

### #735
**Q:** At fixed mean error, does per-tensor scaling versus finer scaling change the bias, with the verdict being bias per scale mode after mean error is matched?
**Verdict:** No. The three modes land within 0.4% of each other in mean
error natively (tensor 0.18882, row 0.18810, block-32 0.18877), and the
biases are −0.00015 / +0.00046 / +0.00099 — all ~0.3–0.5% of mean error,
none distinguishable from zero at these sample sizes. Granularity does
not manufacture or remove bias on Gaussian GEMM work.

### #736
**Q:** Is FP8 error correlated across output channels, measuring cross-channel error covariance on repeated inputs, with the verdict being whether channels share error or err independently?
**Verdict:** Independent. Mean cross-channel correlation over 24 repeated
inputs: −0.0033 (max |ρ| 0.114 across sampled pairs, consistent with
sampling noise at these draw counts).

### #737
**Q:** Is FP8 error correlated across output rows for the same input, with the verdict being the row-to-row error correlation coefficient?
**Verdict:** Independent. Mean row-to-row ρ = +0.0021.

### #738
**Q:** Is FP8 error at one sequence position correlated with error at neighboring positions, with the verdict being the positional error correlation as a function of distance?
**Verdict:** Effectively independent. ρ by distance along the output
axis: d=1: 0.0128, d=2: 0.0027, d=4: 0.0008, d=8: 0.0000, d=16: −0.0046.
The tiny d=1 value is the shared-scale coupling; it is gone by d=4.

### #739
**Q:** Does FP8 error grow faster than linearly with input magnitude, binning error by input size, with the verdict being the fitted growth exponent?
**Verdict:** Exactly linearly. Sweeping input scale 0.01→30, the
*relative* error growth exponent is −2×10⁻¹⁶ (zero): absolute error
grows with exponent 1.00. FP8 error is proportional to input magnitude,
never superlinear in it.

### #740
**Q:** Does FP8 error depend on input sign beyond magnitude, comparing error for mirrored positive and negative inputs, with the verdict being any sign-conditioned error difference?
**Verdict:** No sign dependence at all. Mirrored inputs produce bitwise-
mirrored errors (err(−A) = −err(A) exactly); mean |err| identical to
all printed digits; biases exactly opposite.

### #741
**Q:** Does an input element contribute more error depending on its position in the reduction, tested by permuting reduction order, with the verdict being the position-weighted error contribution?
**Verdict:** Position contributes nothing; the pairing contributes
everything. Permuting the reduction order moves each element's error
contribution with it (correlation 1.0 between the original profile
re-indexed by the permutation and the permuted run's profile), and the
raw profile is flat (first decile 0.00794 vs last 0.00802). An element's
error contribution is |e_a·b| + |e_b·a| for its pair — a property of the
values, not the slot.

### #742
**Q:** Does FP8 error contain a periodic component across output index, tested by spectral analysis of the error sequence, with the verdict being any peak frequency and its strength?
**Verdict:** No periodic component. The averaged error spectrum is flat:
the largest bin stands 1.24× over the median bin — pure χ² noise floor.
A real periodic line would stand 10–100× over it.

### #743
**Q:** Are large FP8 errors aligned to tile boundaries in the output, mapping error against position within the compute tile, with the verdict being the boundary-versus-interior error ratio?
**Verdict:** No alignment (GPU kernel, real `_scaled_mm`). Boundary/
interior mean-error ratio: 1.021 at 64×64 tiling, 0.998 at 128×128.
Whatever tile the kernel used, its edges are invisible in the error map.

### #744
**Q:** How large is FP8 error in attention logits compared with error in the value path on the same layer, with the verdict being which path carries the larger relative error?
**Verdict:** The logits carry more. Real Glimmer layer-10 Wq/Wk/Wv,
one head slice: logit relative error 0.0513 vs value-path 0.0379 —
logits are ~1.35× worse, because the logit path multiplies two
quantised projections (Q·K) while the value path carries one (V) under
an averaging attention matrix.

### #745
**Q:** How large is FP8 error in MLP up-projection outputs compared with down-projection outputs, with the verdict being which projection is more error-sensitive in shape and tail?
**Verdict:** Same size, different tail. Real layer-10 matrices:
up-projection rel err 0.03740, down-projection 0.03747 — identical.
But the down-projection's p99 absolute tail is 1.72× the up's (0.0417 vs
0.0243): the down mix (19,968-wide reduction over gated activations) is
where the MLP's worst elements live.

### #746
**Q:** Does the single worst FP8 error element predict downstream task degradation better than mean error does, with the verdict being which statistic tracks task loss across inputs?
**Verdict:** The worst element wins. Across 12 draws through an 8-matrix
real-weight stack (task proxy = argmax flips): corr(flips, max|err|) =
0.52 vs corr(flips, mean|err|) = 0.20. Mean error is a weak predictor of
damage; the single worst element is 2.6× more informative.

### #747
**Q:** As FP8 error compounds across layers, does total error grow like a random walk or like systematic accumulation, with the verdict being the fitted growth law against layer count?
**Verdict:** Random walk. Chained quantised blocks, 24 layers: fitted
growth exponent 0.497 (rel err 0.037 → 0.166 by layer 24, sampled every
6). Independent per-layer errors adding in quadrature — no systematic
compounding.

### #748
**Q:** When two FP8 quantizations feed a summed pair of paths, do their errors cancel or reinforce, with the verdict being the summed error versus the error predicted if the two were independent?
**Verdict:** Neither — they add as independent noise. Summed-path RMS
error 0.3345 vs the independent prediction 0.3349 (single path 0.2364;
√2 × that = 0.3343). Cancellation and reinforcement both measure zero.

### #749
**Q:** What share of total FP8 error energy sits in a small set of outlier channels, with the verdict being the share held by the top one percent of channels?
**Verdict:** No outlier channels exist on Gaussian work. Top 1% of
channels hold 1.09% of error energy; top 10% hold 12.3%. The energy
distribution across channels is as flat as the channels themselves.

### #750
**Q:** Is FP8 error asymmetric, comparing the distribution for positive outputs versus negative outputs, with the verdict being the difference in tail weight between the two sides?
**Verdict:** Symmetric. Positive-output errors: p99 0.6194, mean 0.18882;
negative-output: p99 0.6161, mean 0.18881. Tail-weight difference <0.6%.

### #751
**Q:** Does the FP8 error histogram carry a rounding fingerprint, looking for the pattern expected from round-to-nearest versus truncation, with the verdict being which rounding behavior the histogram matches?
**Verdict:** Round-to-nearest-even, unambiguously. The normalised
rounding residual (dequant − x)/step has mean −0.025, std 0.328, and
range reaching exactly +0.5 — truncation would give mean −0.5 and a
one-sided [−1, 0] range. (The residual's −1.0 floor values are a
step-attribution artefact at exponent boundaries in this analysis, not
data: the bulk moments and the +0.5 cap are the fingerprint. The exact
tie behaviour is #805.)

### #752
**Q:** At fixed mean error, does finer scale granularity thin the tail or only move error around, with the verdict being the tail statistic per granularity after matching means?
**Verdict:** Neither thins nor fattens — the tail is granularity-blind
on this work. p99 by mode (means matched within 0.4%): tensor 0.6172,
row 0.6098, block-32 0.6137. A 1% spread, inside draw noise. (On
scale-*mismatched* distributions granularity matters enormously — SCALE
family; on homogeneous Gaussian tensors there is nothing for finer
scales to fix.)

### #753
**Q:** Can inputs be constructed that maximize FP8 tail error while keeping mean error ordinary, with the verdict being the largest tail-to-mean ratio the search achieves?
**Verdict:** Yes — 842×, ~150× the Gaussian ratio. Construction: one
row scaled 300× among 0.1-scale rows under a shared per-tensor scale
(the outlier row captures the scale; its own outputs carry the damage).
Best found: max/mean = 841.8 at mean error 0.32× the Gaussian baseline,
with p99/mean only 1.56 — the catastrophe is a single output, invisible
to every statistic except the max. This is the adversarial form of
#746's lesson.

### #754
**Q:** Do rarely used embedding rows carry different FP8 error shape than frequently used rows, with the verdict being the tail and bias comparison between rare and common rows?
**Verdict:** No difference. Under one global scale over a 4,096-row
embedding with Zipf usage: common rows' mean relative error 0.02255,
rare rows' 0.02252; correlation of per-row relative error with row
norm −0.009. Usage frequency is not an FP8 variable; per-row relative
error is uniform because the format is scale-invariant per row.

### #755
**Q:** How peaked and heavy-tailed is the FP8 error distribution in kurtosis terms, with the verdict being excess kurtosis per format against a Gaussian of the same variance?
**Verdict:** Gaussian. Excess kurtosis: e4m3 0.041, e5m2 0.022 — both
within noise of 0 at 65k samples. Neither format's GEMM error is
peaked or heavy-tailed relative to a Gaussian.

### #756
**Q:** Is the FP8 error distribution skewed, and in which direction per format, with the verdict being the signed skewness for e4m3 and e5m2?
**Verdict:** Unskewed. e4m3 −0.0008, e5m2 −0.0044 — zero at this
resolution, no direction to report.

### #757
**Q:** Is the FP8 error distribution multimodal, tested by fitting mixture components to the histogram, with the verdict being the number of modes and what input property separates them?
**Verdict:** One mode. A 2-component Gaussian mixture buys 3.5 nats of
log-likelihood on ~36k points and splits into two near-identical
components (means ∓0.15–0.18σ, sds 0.92/1.06, weights ~50/50) — the
signature of fitting noise, not structure. The natural candidate
separator, output magnitude, does not separate anything: error std for
small outputs 0.2364 vs large outputs 0.2378.

### #758
**Q:** How does FP8 error shape change for inputs near the subnormal boundary, with the verdict being error statistics in the lowest exponent bins versus normal bins?
**Verdict:** The subnormal band is 3.4× worse in relative terms and
caps at 33% error. Scalar e4m3fn casts: subnormal band (2⁻⁹…2⁻⁶) mean
relative error 0.0736, max 0.3333; low normals 0.0216; mid normals
0.0216. Absolute error stays tiny — this is a relative-error cliff at
the format's floor, the same floor EDGE #422/#423 found dominating
real checkpoints.

### #759
**Q:** How does FP8 error behave just below the scale overflow point, with the verdict being whether error jumps in a cliff or grows smoothly as values approach saturation?
**Verdict:** Smooth — there is no approach cliff when scaling is done
right. Sweeping input scale 0.5→1.2× the amax-fitted value: relative
RMS error is flat (0.02638–0.02647) and the saturated share stays
~10⁻⁵. The cliff exists only AT the boundary for values cast past it
(the lane-schism's NaN/saturate behaviour), not on the approach.

### #760
**Q:** How does FP8 error behave for values near underflow to zero, with the verdict being the share of small values flushed or coarsely represented?
**Verdict:** In the band [2⁻¹², 2⁻⁶): 4.74% of values round to zero
outright, and the survivors carry mean relative error 9.44% (vs 2.16%
in the normal range). Nothing is "flushed" by a mode — values below
half the smallest subnormal (2⁻¹⁰) round to zero by RNE arithmetic.

### #761
**Q:** Is FP8 error on consecutive generated tokens correlated, with the verdict being the lag-one error correlation across token steps?
**Verdict:** Weakly, and it does not decay. In a 40-step quantised
recurrent loop: lag-1 error correlation 0.178, lag-4 0.225. The shared
component is the weight-quantisation error, which every step re-uses;
the per-step activation error is fresh. (Proxy loop, not a live
decoder — the mechanism it isolates is the shared-weights term.)

### #762
**Q:** Is FP8 error for one batch element predictive of error for another element sharing the same weights, with the verdict being the cross-element error correlation?
**Verdict:** No. Mean cross-element correlation −0.002 (max |ρ| 0.22
across sampled pairs = noise). Sharing quantised weights does not make
one element's error predict another's — each element's error is owned
by its own activations, despite the weight error being literally the
same numbers.

### #763
**Q:** Which contributes the more structured error, weight quantization or activation quantization, measured by enabling each alone, with the verdict being which source owns the bias and which owns the tail?
**Verdict:** Neither owns anything — the two sources are statistical
twins. Weights-only: bias −0.00022, mean 0.1338, p99/mean 3.277,
max/mean 5.82. Activations-only: bias −0.00067, mean 0.1328, p99/mean
3.259, max/mean 5.32. Both biases are zero; both tails are the same
Gaussian tail. Structure cannot be assigned to a source.

### #764
**Q:** Does FP8 error variance scale in proportion to output magnitude or stay constant across magnitude bins, with the verdict being whether the error is multiplicative, additive, or mixed?
**Verdict:** Additive. Error variance across output-magnitude octiles
varies by a factor of 1.05 while the magnitude itself varies 7×.
Consequence: relative error falls as 1/|output| — small outputs are
where FP8 GEMM error lives in relative terms (see #765/#796).

### #765
**Q:** Where do absolute error and relative error disagree most, mapping outputs where one is small and the other large, with the verdict being the size and location of the disagreement region?
**Verdict:** 4.84% of outputs have below-median absolute error but
>10% relative error. They live exactly where #764 predicts: at small
|output| (median 0.44 vs the overall median 4.26) — the near-cancellation
outputs. 22.8% of all outputs exceed 10% relative error; the
disagreement region is the small-output fifth of the distribution.

### #766
**Q:** How does FP8 error shape change as input sparsity rises, with the verdict being error statistics per sparsity level including the all-zero edge case?
**Verdict:** Error deflates monotonically with sparsity and vanishes at
the edge. Mean |err|: 0% sparse 0.1888, 50% 0.1331, 90% 0.0588, 99%
0.0168, 100% exactly 0. Max follows the same curve (1.040 → 0.228 → 0).
Zeroed elements contribute no error and shrink the effective reduction;
shape stays Gaussian throughout.

### #767
**Q:** How are non-finite values in FP8 inputs propagated, counting outputs that become non-finite or silently finite, with the verdict being the propagation rate per lane?
**Verdict:** One bad code poisons exactly its own output row — all of
it, nothing else, nothing silently. GPU `_scaled_mm`, one planted code
in a 128×128 GEMM: NaN code in e4m3fn → 128/128 non-finite outputs in
row 0, 0 in the other 127 rows; Inf code in e5m2 → same 128/128 row
pattern; NaN in e5m2 → same. Propagation rate: 1 row per bad code,
0 silent-finite conversions inside the poisoned row, 0 spread beyond it.

### #768
**Q:** Is saturation error at the largest representable FP8 value symmetric for positive and negative saturation, with the verdict being the two saturation error magnitudes compared?
**Verdict:** Perfectly symmetric. e4m3fn cast at ±4× max finite:
saturation error 1344.0 on both signs (identical). e5m2 produces Inf on
both signs. The formats are sign-mirrored at the ceiling as at zero
(#740).

### #769
**Q:** Does the FP8 error histogram show lattice structure with spikes spaced by representable value gaps, with the verdict being the detected spacing versus the theoretical gap per exponent bin?
**Verdict:** The lattice is exact. Measured median gap between
consecutive dequantised values vs theory 2^(e−3): bin −4: 0.0078125 =
0.0078125; bin −1: 0.0625 = 0.0625; bin 2: 0.5 = 0.5; bin 5: 4.0 = 4.0.
No missing or extra rungs anywhere in the swept range.

### #770
**Q:** Does FP8 bias drift as the scale factor itself grows, binning bias by scale magnitude, with the verdict being the bias-versus-scale trend?
**Verdict:** No drift. Bias normalised by mean |err| is −0.000818 at
every scale from 0.01 to 100 — bit-for-bit the same computation, as
scale-invariance requires. (Unnormalised bias scales linearly with the
data, like everything else; there is no scale-dependent component.)

### #771
**Q:** Does shifting the input distribution mean create FP8 bias even at fixed spread, with the verdict being bias as a function of the imposed offset?
**Verdict:** Yes — an offset is the one reliable bias factory in this
family. Adding a constant to all activations: offset 0 → bias −0.00015,
mean |err| 0.1888; offset 0.5 → +0.00333, 0.2324; 1.0 → +0.00784,
0.3312; 2.0 → +0.01445, 0.5751; 4.0 → +0.03404, 1.1395. Bias grows
monotonically and mean error grows 6× — a DC component wastes the
format's range on a constant and correlates every rounding in the
reduction. (Same cell as #831.)

### #772
**Q:** Are e4m3 and e5m2 errors on the same input correlated with each other, with the verdict being whether the two formats share a common-mode error component?
**Verdict:** They are *anti*-correlated: ρ = −0.239 between the two
formats' error fields on identical inputs. There is no common-mode
component to share — where e4m3's grid rounds a value up, e5m2's
coarser, differently-phased grid tends to round it down. Mechanism
(grid interleaving) is plausible but not established → WHY-OWED W34.

### #773
**Q:** Does averaging several independent FP8 passes shrink error like independent noise or does a shared component survive, with the verdict being the error floor that averaging cannot remove?
**Verdict:** Both halves, cleanly separated. Deterministic passes are
bitwise identical, so averaging them removes exactly nothing (floor =
100% of the error). With stochastic-rounding passes (the only way to
make passes independent): mean |err| falls 0.2659 (1 pass) → 0.1334
(4) → 0.0674 (16) — close to 1/√n with the floor not yet visible at
n=16. The floor that averaging cannot remove is the deterministic
quantisation itself.

### #774
**Q:** How does FP8 error accumulate in the residual stream across a full block stack, measuring the stream error after each block, with the verdict being whether stream error saturates or keeps growing?
**Verdict:** Keeps growing like a random walk; no saturation in 24
blocks. Stream relative error: block 1: 0.0264, block 12: 0.0910,
block 24: 0.1267; fitted exponent 0.491. The residual connection does
not dilute the error away — each block's quantisation adds its own
independent increment to the stream.

### #775
**Q:** How does FP8 logit error translate into probability error after softmax, with the verdict being whether softmax amplifies or suppresses the logit tail?
**Verdict:** Suppresses, by ~100×. Logit error p99 0.168 → probability
error p99 0.00138. The top-1 probability moves 0.0149 on average. The
worst probability error (0.083) lands on mid-range probabilities, not
the winner. Softmax is an error contractor for everything except
near-ties (which are #777's margin story).

### #776
**Q:** How often does FP8 error change the ranking of the top few logits even when mean error is small, with the verdict being the ranking-flip rate per mean-error level?
**Verdict:** Ranking damage tracks mean error smoothly. Top-5 kept of
5: e4m3 (mean err 0.188) 4.80, e5m2 (0.374) 4.66, clipped e4m3 (0.157)
4.82. Top-1 flip rates: 5.1% / 12.1% / 3.1% respectively. There is no
threshold where rankings suddenly break — the flip rate is a smooth,
roughly linear function of error size, mediated by margins (#777).

### #777
**Q:** How often does FP8 error flip the argmax token, with the verdict being flip rate as a function of the margin between the top two logits?
**Verdict:** Flips are a margin phenomenon, full stop. By top-2 margin
quintile: 21.2%, 3.8%, 0%, 0%, 0%. Overall flip rate 5.1%, and every
flip lives in the bottom two margin quintiles. Given the margin, the
format adds no surprises.

### #778
**Q:** When the calibration data used to set FP8 scales mismatches the real input domain, how does the error shape change, with the verdict being the tail and bias shift under domain mismatch?
**Verdict:** Mismatch is expensive — the priciest calibration failure
in the family. Scales fitted on Gaussian data, frozen, then applied to
heavy-tailed (t₃) inputs: mean |err| 1.436 vs 0.266 with refitted
scales (5.4×), bias grows ~8× (−0.0012 → +0.0096), and 0.45% of inputs
saturate outright. The tail shift is the story: the mismatched run's
error is dominated by values the calibration never saw. (The SCALE
family's #154 found mismatch one-directional; this is its price tag.)

### #779
**Q:** How does FP8 error shape differ between Gaussian, uniform, and heavy-tailed input distributions at matched variance, with the verdict being which input family produces the worst tail?
**Verdict:** Heavy-tailed inputs, by the max statistic only. mean
|err|: Gaussian 0.1895, uniform 0.1875, heavy-tail 0.1827 (all matched);
p99/mean ~3.24–3.49 for all; max/mean: 5.51 / 5.42 / **10.39**. The
input family's tail passes through to the error's extreme order
statistic while leaving the body of the distribution untouched.

### #780
**Q:** How does input correlation change FP8 error shape compared with independent inputs at matched variance, with the verdict being the tail change caused by correlation alone?
**Verdict:** Correlation fattens the tail without touching the mean.
ρ=0: mean 0.1906, p99/mean 3.24. ρ=0.5: 0.1811, 3.95. ρ=0.9: 0.1693,
5.16. Shared input components make per-output errors land together —
the mean even falls slightly (the shared scale fits better) while the
joint tail grows ~60%.

### #781
**Q:** When a single reduction element is a large outlier, how is the resulting FP8 error distributed across outputs, with the verdict being whether the damage is localized or spread evenly?
**Verdict:** Localised to the outlier's row, spread across its
channels. One element set to 300 in a 256×512 activation: that row's
mean |err| 2.218 vs 0.189 for all other rows (11.7×); other rows are
statistically untouched. Within the row, the damage distributes across
channels in proportion to the paired weights.

### #782
**Q:** Is FP8 error systematically larger in the first or last output channels, with the verdict being the channel-position error profile after averaging many inputs?
**Verdict:** Flat. Edge-vs-middle profile ratio 0.9995; first-8 channel
means 0.169–0.206, last-8 0.190–0.201, no trend. There is no positional
structure to exploit or fix. (The channel *identity* matters — #783 —
the position doesn't.)

### #783
**Q:** Does FP8 error follow the channel or the position, tested by permuting channel order and checking whether high-error spots move, with the verdict being channel-bound versus position-bound error?
**Verdict:** Channel-bound, exactly. Permute the weight columns and
the per-channel error profile permutes with them: correlation between
the original profile and the permuted-back profile is 1.0; correlation
with position is −0.006. A channel's error is a property of its weight
column (see #792), full stop.

### #784
**Q:** Is FP8 error bit-reproducible across repeated runs on identical inputs in each lane, with the verdict being the share of outputs that differ between runs?
**Verdict:** Bit-reproducible in both lanes. 19 repeated torch
`_scaled_mm` calls: 0 differing elements of 65,536. 9 Triton kernel
repeats: 0 differing. Share of outputs that differ between runs: 0.0 —
on this stack, at these shapes, FP8 GEMM is a deterministic function.

### #785
**Q:** Do different lanes produce correlated FP8 errors on identical math, with the verdict being the cross-lane error correlation and whether any lane has a unique bias?
**Verdict:** The lanes produce the *same* error. Torch vs Triton on
identical inputs: error correlation 1.000000 (to 12 places), biases
0.002644 vs 0.002644, mean |err| 4.2862219 vs 4.2862218. There is no
lane-unique bias and no lane-unique error — both kernels' outputs
differ from the exact product by the storage quantisation alone;
their accumulation arithmetic agrees below fp32 visibility at this
shape. (First run of this cell shipped with the Triton scale factor
dropped and read garbage; the corrected cell is jobs/err_patch.py —
incident in CAMPAIGN-LOG.)

### #786
**Q:** Does changing accumulation order through split reduction change FP8 error shape, with the verdict being tail and bias per accumulation scheme at matched mean?
**Verdict:** No scheme changes anything. Sequential fp32, pairwise
fp32, Kahan fp32, and fp64 accumulation over the same quantised
products agree to the 5th decimal on mean (0.1887964…), bias
(−0.0021429…), and p99 (0.62240…). The accumulation contributes
nothing measurable at K=512 — the error was already fully determined
at storage (the ACCUM family's #289 conclusion, re-derived from the
shape side).

### #787
**Q:** Does accumulation in higher precision change FP8 error shape or only its size, with the verdict being which shape statistics move when accumulation precision changes?
**Verdict:** Barely even the size. fp64 vs fp32 accumulation: identical
statistics (#786). Dropping to bf16 chunked accumulation: mean |err|
+1.4%, p99 +2.1%, bias and excess kurtosis unmoved (0.087 vs 0.098).
Shape statistics do not move with accumulation precision; at most the
overall scale inflates a percent or two when accumulation gets coarse.

### #788
**Q:** Where a lane offers stochastic rounding for FP8, does it remove bias at the cost of tail, with the verdict being bias and tail under stochastic versus deterministic rounding?
**Verdict:** No lane on this stack offers stochastic rounding for FP8
GEMM — there is no toggle to flip in torch or Triton. Measured with a
dithered cast standing in for SR: bias +0.285 (RNE) → −0.660 (SR) —
not removed, sign-flipped by this draw — while mean |err| rises 43%
(47.8 → 68.2) and p99 rises 45% (156.8 → 227.8). SR at the cast buys
nothing at GEMM level on this stack, consistent with FMT #38. (The
one place SR pays is pass-averaging, #773/#840, where independence is
the point.)

### #789
**Q:** How does FP8 error in the backward pass differ in shape from forward-pass error on the same layer, with the verdict being the bias and tail comparison between directions?
**Verdict:** It doesn't differ — but you have to build the backward
yourself: torch reports "derivative for aten::_scaled_mm is not
implemented", so an FP8 training loop on this stack is hand-rolled
straight-through or nothing. The hand-rolled gradient GEMMs (the STE
pattern): forward bias +0.012, mean 3.044, p99 10.22; grad_x +0.069,
3.053, 10.12; grad_W +0.009, 2.130, 7.29 (its reduction is half the
length). Same shapes, same zero bias; direction is not an error
variable.

### #790
**Q:** Is FP8 error shape different when the same operation runs transposed, with the verdict being whether transposition moves the bias or the tail?
**Verdict:** Identical — in the reference, literally bitwise. Computing
Bᵀ@Aᵀ and transposing back reproduces the untransposed error field
exactly (correlation 1.0, equal-element share 1.0, bias and p99 equal
to all digits): the same products are summed, so the same error comes
out. Any transposition effect on real hardware would be a kernel-pick
effect (LAYOUT family), not a math effect.

### #791
**Q:** Are large FP8 errors bursty, clustering together in the output, or isolated, with the verdict being the cluster size distribution of above-threshold errors?
**Verdict:** Isolated. Above-p99 errors form clusters of mean size
1.014 (independence predicts 1.010), max cluster 2, across 647
clusters. Large errors do not travel in packs.

### #792
**Q:** Does FP8 error correlate with per-channel weight magnitude, with the verdict being the error-versus-weight-size trend across channels?
**Verdict:** Yes, moderately: ρ = +0.51 between a channel's mean error
and its weight-column norm. Big columns carry big errors — the
channel-bound structure behind #783. It is a trend, not a law (ρ² =
0.26).

### #793
**Q:** Does FP8 error correlate with per-token activation magnitude, with the verdict being which tokens carry the largest errors and whether magnitude explains it?
**Verdict:** Yes, partially. ρ = +0.57 between a row's mean error and
its activation norm (R² = 0.32): the largest-error tokens are the
largest-norm tokens, and magnitude explains about a third of the
variance. The other two-thirds are direction, not size.

### #794
**Q:** Is FP8 error superlinear when both factors of a product are large, compared with only one being large, with the verdict being the interaction term in the error fit?
**Verdict:** No interaction — if anything the reverse. Relative cast
error of products: both-large 2.25%, one-large 2.41%, both-small
8.65%. Being jointly large costs nothing extra; being small is what
costs (the subnormal floor again). The interaction term is ~0; the
main effect is magnitude regime, negatively signed.

### #795
**Q:** How often does FP8 error flip the sign of an output, with the verdict being the sign-flip rate binned by true output magnitude?
**Verdict:** Sign flips live only at the bottom. By |output| octile:
8.90% in the smallest octile, then 0.0% in every other octile. An FP8
GEMM never flips the sign of an output that has any magnitude to
speak of; flips are the near-zero outputs jittering across the line.

### #796
**Q:** How does relative FP8 error behave for outputs whose true value is near zero through cancellation, with the verdict being the relative error distribution in the near-zero bin?
**Verdict:** It explodes, as #764's additivity requires. In the
bottom 5% of |output|: median relative error 85.8%, p90 469%. The
absolute error in that bin is the same as everywhere else — the
relative error is a property of the denominator, not the quantisation.

### #797
**Q:** When a reduction sum nearly cancels, how large does FP8 error become relative to the surviving result, with the verdict being error growth as a function of the cancellation ratio?
**Verdict:** Absolute error is cancellation-blind; relative error is
the reciprocal of survival. Across constructed cancellation arms the
mean absolute error holds at 0.65–0.68 while outputs filtered to <5%
survival of their gross sum show mean relative error 0.47–0.75. Error
growth as a function of cancellation ratio ≈ (1/survival − 1) applied
to a constant absolute error — there is no extra cancellation penalty
in the quantisation itself.

### #798
**Q:** As reduction length grows, does FP8 error grow with the square root of length or linearly, with the verdict being the fitted growth exponent that separates random from systematic error?
**Verdict:** Random. With output scale held constant (B rescaled by
1/√K), absolute RMS error is flat across K = 64…4096 (fitted exponent
0.001) and relative RMS is constant at 0.037. In unrescaled terms:
absolute error grows as √K while the signal grows as √K — the relative
error is K-invariant, which is only possible if per-term errors are
independent (a systematic component would compound linearly and show
up in the relative figure).

### #799
**Q:** How does FP8 error shape change after normalization layers rescale the inputs, with the verdict being error statistics for normalized versus raw inputs at matched scale?
**Verdict:** Normalisation is a non-event for error shape. RMS-normalised
inputs vs raw at matched scale: mean |err| 0.18808 vs 0.18882, relative
error 0.03728 vs 0.03749. Per-row rescaling is exactly what per-row
scales already do; the normaliser adds nothing and costs nothing.

### #800
**Q:** What tail index best describes the extreme FP8 error distribution, fitted on the largest errors, with the verdict being whether extremes follow a power-law or an exponential tail?
**Verdict:** Exponential-type (Gaussian-class), not power-law. Hill
estimator: 0.112 on the top 1%, 0.084 on the top 0.1% — in the range a
Gaussian sample of this size produces, and falling as the threshold
rises, the opposite of a power law's stability.

### #801
**Q:** How does the single maximum FP8 error grow as more outputs are produced, with the verdict being whether max growth matches independent sampling from the measured distribution?
**Verdict:** It grows logarithmically, as independent Gaussian sampling
predicts. Subsample maxima of the measured error field: n=1,000 →
0.847; 10,000 → 0.975; 65,536 → 1.053. Each decade of outputs buys
~8–15% more max — √log n growth, not the n^Hill growth a power-law
tail would give (companion to #800).

### #802
**Q:** Does FP8 bias differ by exponent bin of the output, with the verdict being a bias-per-bin profile that shows where systematic error lives?
**Verdict:** Systematic error doesn't live anywhere measurable. Bias by
output binade: [2⁻⁶,2⁻⁵): −0.0209 (n=121, noisy); [2⁻³,2⁻²): +0.0013;
[1,2): −0.0049; [8,16): −0.0017 — against a mean |err| of ~0.18–0.19
in every bin. The largest |bias| sits in the smallest, thinnest bin
and is still only 11% of that bin's mean error; no bin shows a
systematic component worth the name.

### #803
**Q:** Do inputs with simple mantissa patterns, such as trailing zeros, carry measurably different FP8 error than random mantissas, with the verdict being the pattern-conditioned error difference?
**Verdict:** Yes — patterned inputs are cheaper, because half of them
are exact. Multiples of 1/16: 49.0% cast with zero error; mean cast
error 0.03985 vs 0.04219 for random-mantissa inputs (−5.5%). The
format rewards values that already live near its lattice (#769).

### #804
**Q:** Do exactly representable FP8 inputs produce exactly zero quantization error through a full operation, with the verdict being any nonzero error that must then come from accumulation rather than representation?
**Verdict:** Exactly zero — through the whole GEMM. Inputs drawn from
multiples of 0.25 (verified exactly representable in e4m3fn): output
error max = 0.0 in float64 accumulation AND in float32 accumulation at
this size (the products and partial sums stay inside fp32's exact
integer-like range). Representation error is the only error source
until magnitudes or lengths grow enough to wake accumulation up
(ACCUM #289 puts that boundary far out).

### #805
**Q:** How are exact midpoints between representable FP8 values rounded, counted across many midpoint cases, with the verdict being the tie-breaking rule the counts reveal?
**Verdict:** Round-to-nearest-even, exactly, on all 126 midpoints of
the e4m3fn positive range: a midpoint rounds up when its lower
neighbour's mantissa is odd (100% of cases) and down when even (0%
up). No exceptions, no asymmetry — the reference converter and the
#751 fingerprint agree.

### #806
**Q:** How are signed zeros handled through FP8 operations, with the verdict being whether sign of zero is preserved and whether it ever affects a nonzero result?
**Verdict:** The sign of zero is dropped, and it never matters.
Storage: −0.0 quantises to code 0 (+0) in the reference converter.
GPU: flipping every zero code in A from +0 to −0 changes 0 of 4,096
`_scaled_mm` outputs. (The WMMA lane's stronger statement is EDGE
#364–#366: signed zero does not survive the lane at all.)

### #807
**Q:** In grouped expert computation, does FP8 error shape differ between popular experts and rarely routed experts, with the verdict being the per-expert tail comparison?
**Verdict:** Popularity is not a variable; scale is. Eight synthetic
experts with graded weight scales: per-expert error tracks the
expert's own scale (0.0068 → 0.0210 across the graded range) under
both per-expert and shared scaling — and the shared-scale column is
within 0.1% of the per-expert column for every expert, because these
experts' scales span only ~3×. A rarely-routed expert gets exactly
the error its weights imply; routing frequency never enters. (With
widely-divergent expert scales the shared-scale penalty appears —
that is #828's block effect at expert granularity.)

### #808
**Q:** How often does FP8 error in a router change which expert a token is sent to, with the verdict being the routing-flip rate versus the margin between expert scores?
**Verdict:** Flips are bought entirely by small margins. Synthetic
16-expert router: overall flip rate 3.32%, by margin quintile:
16.5%, 0%, 0%, 0%, 0%. The real-checkpoint companion measurement is
EDGE #412/#413: 26.6% of top-8 slots flip on real Glimmer router
logits — real margins are simply much smaller than this synthetic
router's.

### #809
**Q:** When keys and values are stored in FP8 in a cache, how does retrieval error grow with cache age and sequence length, with the verdict being error versus position in the cached sequence?
**Verdict:** It doesn't grow. Per-token scales: K error first-32
positions 0.00862 vs last-32 0.00891; V 0.00884 vs 0.00858. Cache-wide
scale: 0.00893/0.00908 (K), 0.00919/0.00880 (V). Position and age are
flat in both modes — an entry's error is fixed at insert time and the
cache does not degrade it. (What grows with sequence length is the
*number* of errored entries an attention row averages over, which
dilutes rather than compounds.)

### #810
**Q:** Does the special first-token position in attention carry different FP8 error than ordinary positions, with the verdict being its error statistics versus the position average?
**Verdict:** Not established as special. Single-query cell: position 0
error 0.0106, position 1 0.0137, mean of the remaining 254 positions
0.0050 — but the maximum over ordinary positions is 0.0215, larger
than both. The first two positions sit above the mean yet inside the
ordinary spread; whether the elevation is real needs a multi-query
hunt → WHY-OWED W35.

### #811
**Q:** Does FP8 error on the first generated token cascade into later tokens more than an equal error injected later, with the verdict being downstream divergence per injection point?
**Verdict:** No cascade advantage for early positions — in a single
attention layer, position is irrelevant. Injecting an FP8-sized error
into one key at positions 0, 1, 32, 127: downstream output shift RMS
0.000351 / 0.000425 / 0.000397 / 0.000391 — flat within noise, and the
shift at positions *after* the injection equals the global shift.
Attention averages an insult out; it does not amplify the early ones.
(Multi-layer autoregressive cascade is the #849 loop, which grows as
√steps regardless of where error enters.)

### #812
**Q:** Does an equal mean FP8 error hurt more when it lands in an early layer than a late layer, with the verdict being task degradation per layer of injection?
**Verdict:** On this stack, late hurts more — because the stack
contracts. Equal-magnitude noise injected at layer l of an 8-matrix
real-weight chain (no residual connections): output rel err by layer
0–4: 0.0 (below 10⁻⁷), layer 5: 2.9×10⁻⁷, layer 6: 6.4×10⁻⁴ (1 flip),
layer 7: 0.104 (5 flips) — vs the natural all-layer FP8 error of
0.105. Early injections are shrunk away by the contractive matrices
before they reach the output; the last layer's error lands undiluted.
Caveat stated plainly: a residual stream preserves early signals
(#774), so the ordering is a property of contractive stacks, not of
depth itself.

### #813
**Q:** Can synthetic noise shaped like measured FP8 error reproduce the downstream effect of real FP8, with the verdict being the gap between shaped noise and the real thing at matched variance?
**Verdict:** Yes, almost exactly. Noise resampled from the real FP8
error pool, injected per-layer at matched variance through the
real-weight stack: output rel err 0.10536, flips 8 — vs real FP8's
0.10519 and 10. The shaped noise reproduces the downstream effect to
within draw noise; FP8 error's *shape* carries no downstream secret
beyond its distribution.

### #814
**Q:** Does Gaussian noise at matched variance cause the same downstream damage as real FP8 error, with the verdict being whether FP8 error shape matters beyond its size?
**Verdict:** The same. Gaussian noise at matched variance: rel err
0.10498, flips 7 vs real FP8's 0.10519 / 10. Shape does not matter
beyond size on this proxy — consistent with the error being Gaussian
to begin with (#755).

### #815
**Q:** Does uniform noise at matched variance cause the same downstream damage as real FP8 error, with the verdict being a second test of whether shape matters beyond size?
**Verdict:** The same again. Uniform noise: rel err 0.10505, flips 6
vs FP8's 0.10519 / 10. Three noise shapes, one damage figure — at
matched variance the downstream stack cannot tell them apart (all
within the flip count's draw noise of each other).

### #816
**Q:** Is the FP8 error vector mostly parallel or perpendicular to the true output vector, with the verdict being the split of error energy between the two components?
**Verdict:** Overwhelmingly perpendicular. Parallel energy share
0.00715 — about 1.8× the isotropic expectation (1/256 = 0.0039) but
still under 1% of the error energy. FP8 error jitters the output's
direction, not its length; the slight parallel excess is the shared
scale coupling.

### #817
**Q:** Is FP8 error concentrated along the top singular directions of the weight matrix, with the verdict being error energy per singular direction versus a flat baseline?
**Verdict:** Mildly. Top singular direction holds 0.00687 of error
energy vs a flat baseline of 0.00391 (1.76×); top-8 hold 5.65% vs
3.13% flat. There is a real tilt toward the top directions — the big
directions amplify both signal and quantisation noise — but 94% of
the energy lives outside the top 8.

### #818
**Q:** How much FP8 error lives inside the low-rank signal subspace versus outside it, with the verdict being the in-subspace share of total error energy?
**Verdict:** 20.5% inside the top-32 singular subspace (vs 12.5% if
flat). Most error energy (79.5%) lives *outside* the signal subspace —
in directions the weights barely use. For downstream consumers that
project back onto the signal (the next layer's weights), much of the
FP8 error is inert.

### #819
**Q:** What is the ratio of spectral norm to overall norm for the FP8 error matrix, with the verdict being whether error is effectively low-rank or spread across all directions?
**Verdict:** Spread. Spectral/Frobenius = 0.1368 — the value a
full-rank Gaussian random matrix of this shape produces (~0.125).
The error matrix is not effectively low-rank by any reading.

### #820
**Q:** What is the effective rank of the FP8 error matrix, with the verdict being the rank needed to capture ninety percent of error energy?
**Verdict:** 121 of 256 (47%). Capturing 90% of FP8 error energy
takes half the space — there is no low-rank shortcut for representing
or correcting it (companion to #819/#821).

### #821
**Q:** Do per-element FP8 errors behave independently, tested by comparing the measured error covariance spectrum against the independent prediction, with the verdict being how far reality departs from independence?
**Verdict:** Barely. Error covariance: top eigenvalue share 1.87%,
effective rank 113 of 256 — close to the independent prediction
(flat spectrum, effective rank ~N/2 for a sample covariance at this
aspect ratio). Reality departs from independence by a few percent of
spectral concentration, the same shared-scale residue seen in #738.

### #822
**Q:** After normalizing each channel by its own error scale, do outlier channels still own the global tail, with the verdict being whether the tail is a scale artifact or a shape property?
**Verdict:** A shape property — barely. After per-channel
standardisation, the top 1% of channels own 1.58% of the global
max-events (flat would be 1%). Normalising away channel scales does
not dissolve the tail; the heaviest standardised excursions are only
mildly concentrated. The tail is in the error's shape, not its
per-channel scaling.

### #823
**Q:** As the clipping point used before FP8 scaling is swept, how do bias and tail trade against each other, with the verdict being the shape of the tradeoff curve and any point that improves both?
**Verdict:** On Gaussian data there is no tradeoff — clipping helps
both, a little, monotonically. Clip quantile 1.0 → 0.95: mean |err|
0.1888 → 0.1698 (−10%), p99 0.6224 → 0.5630 (−9.5%), max 1.0049 →
0.9250, bias stays ~0 throughout (−0.0021 → −0.0006). Every point on
the swept curve improves mean and tail together; the curve flattens
by q0.95. (Heavy-tailed data is where clipping earns its keep and
its tradeoff — #778's saturation share is the cost side.)

### #824
**Q:** With delayed dynamic scaling, how does FP8 error shape evolve in the steps after the input distribution shifts, with the verdict being the number of steps before error returns to baseline shape?
**Verdict:** Zero steps — for the shift type that dominates practice.
A proportional (4×) distribution shift under an 8-step amax-history
scale: error at steps 0, 1, 4, 9 after the shift is identical to
pre-shift (0.022444 vs baseline 0.022490), because relative error is
scale-invariant and the history rescales with the data. Disclosed
design limit: a *shape*-changing shift is the harder case, and it is
the one #825 tests with a spike; SCALE #176's cadence cliff came from
scales that could not follow at all (static/cadence-2), not from a
history window.

### #825
**Q:** When a single batch contains one extreme activation, how many subsequent batches inherit elevated FP8 error through the scale history, with the verdict being the contamination length in batches?
**Verdict:** Zero batches, at a 140× spike. One element at 500 in a
σ0.7 batch raises the history-max scale ~140× for the next 8 steps;
measured error at the spike step 0.02187, then 0.02246 for the whole
window vs baseline 0.02249 — no elevation at all. e4m3's ~2¹⁷ dynamic
range absorbs a 140× scale overshoot by landing the data mid-range
instead of at the subnormal floor. The contamination that *is*
categorical is a non-finite in the history (SCALE #174/#175: one NaN
poisons the scale itself), which is a different mechanism entirely.

### #826
**Q:** After an outlier passes, how quickly does the FP8 scale adapt back, with the verdict being error per step during recovery compared with the pre-outlier baseline?
**Verdict:** There is nothing to recover from (same cell as #825):
per-step errors after the outlier are 0.02246, 0.02246, 0.02246,
0.02246, 0.02246, 0.02246, 0.02246, 0.02265 against a pre-outlier
baseline of 0.02249. The scale "adaptation" is invisible in the error
because the format's range makes the wrong scale nearly free within
~2 orders of magnitude.

### #827
**Q:** In block-scaled FP8, does error grow with position inside the block, with verdict being the within-block error profile from first element to last?
**Verdict:** Flat. Block-32 scaling over lognormal-spread data:
position 0 mean |err| 0.04961, position 16: 0.04952, position 31:
0.04951 (last/first = 0.998). No within-block position effect exists
to exploit.

### #828
**Q:** In a block sharing one scale, how much extra error do the small elements suffer because of the largest element, with the verdict being small-element error versus the block maximum ratio?
**Verdict:** In relative terms 3.5×, in absolute terms almost none.
Elements below 10% of their block max: relative error 2.28% vs 0.65%
for the top decile — but their absolute error is 0.0084, the smallest
in the block. The block max taxes small elements' *relative*
precision (they sit lower in the format's range), never their
absolute contribution.

### #829
**Q:** Is the pooled FP8 error histogram just a mixture of per-scale histograms, tested by separating errors by the scale in force, with the verdict being whether any pooled shape feature survives the split?
**Verdict:** Just a mixture. Standardised cast errors pooled across
scales 0.01/1/100: kurtosis 3.334; per-scale kurtosis 3.328. No pooled
shape feature survives the split — pooling adds nothing because the
standardised per-scale distributions are the same distribution
(scale-invariance again). (The 3.33 here is *scalar cast* error
kurtosis across magnitude bins, not the GEMM error's 0.04 — the GEMM
sum Gaussianises it, #755.)

### #830
**Q:** How much of the total FP8 output error comes from the static weight error interacting with activations versus either source alone, with the verdict being the interaction share of error energy?
**Verdict:** Interaction share: 0.19% — nothing. Weights-only energy
0.02845, activations-only 0.02789, both together 0.05645 vs the
additive prediction 0.05634. The two sources contribute almost
exactly equal, strictly additive shares; the cross-term is a
rounding error on the rounding errors.

### #831
**Q:** Does adding a constant offset to all inputs create FP8 error that a zero-mean version of the same inputs avoids, with the verdict being the offset-induced error increment?
**Verdict:** Yes — 6× at offset 4. Mean |err| 0.1888 (zero-mean) →
1.1395 (offset +4σ). Same cell and numbers as #771: the offset
increment is +0.95 of mean error, the largest single error lever in
the family that isn't a scale failure.

### #832
**Q:** Are FP8 errors on the same output reproducible when only the batch companions change, with the verdict being whether batch composition leaks into per-element error?
**Verdict:** The leak is real but it is *only* the scale. Numpy arm
(per-tensor scaling): the same row's error rises 0.1850 → 0.1989
(+7.5%) when its batch gains eight amax-30 rows — the companions
coarsen the shared scale. GPU arm at a *fixed* scale: the row alone
vs as row 0 of a 256-batch gives bitwise identical outputs. Batch
composition leaks through scale selection, never through the kernel.

### #833
**Q:** Does FP8 error depend on where an element sits within a wavefront-sized group of outputs, with the verdict being any repeating group-periodic error pattern and its period?
**Verdict:** No pattern. From the #743 GPU error map, the
position-within-period error profile's coefficient of variation is
1.3% (period 32), 1.8% (64), 2.5% (128), 3.6% (256), with
max/min ≤ 1.22 — the slow rise with period is the profile averaging
fewer samples, not a wavefront signature. No period stands out.

### #834
**Q:** How does FP8 error on attention probabilities compare between high-entropy and low-entropy attention patterns, with the verdict being which regime suffers the larger probability distortion?
**Verdict:** A tie in absolute terms, opposite stories in relative
terms. Probability L1 error: low-entropy e4m3 0.02262, high-entropy
0.02264; e5m2 0.04488 / 0.04571. Neither regime distorts more in L1.
In relative terms (high-entropy arm): small probabilities carry
e4m3 relative error 0.214 vs e5m2's 0.044 — e5m2's subnormal reach
protects the small weights (the A1 family's #52 result, again);
large weights: 0.0223 vs 0.0435, e4m3 ahead. (The low-entropy arm's
probability bins were too concentrated to populate the small/large
split — disclosed.)

### #835
**Q:** Does FP8 error preferentially corrupt small attention weights or large ones in relative terms, with the verdict being relative error binned by attention weight size?
**Verdict:** Small ones, in e4m3 only. Relative error by weight size
(high-entropy arm): e4m3 — small (p<0.001) 0.214, large (p>0.05)
0.0223 (a 9.6× gradient); e5m2 — small 0.0444, large 0.0435 (flat).
e4m3's floor is what small probabilities hit; e5m2 pays a uniform
~4.4% everywhere instead.

### #836
**Q:** How does FP8 error in one head of a multi-head layer correlate with error in other heads on the same input, with the verdict being the cross-head error correlation?
**Verdict:** Independent across heads. Real layer-10 Wq in 4 head
slices sharing one input: mean cross-head error correlation 0.0087
(pairs −0.007…+0.045). Heads share the input and the format, not the
error.

### #837
**Q:** Does FP8 error change the effective temperature of a sampled distribution, measured by the entropy shift of outputs, with the verdict being the entropy change per format?
**Verdict:** Yes — FP8 sharpens. Entropy shift of the output
distribution after FP8 logit quantisation: e4m3 −0.0073 ± 0.0710
nats; e5m2 −0.0578 ± 0.1510. Both formats lower entropy (raise the
effective temperature's inverse — the distribution gets peakier),
e5m2 ~8× more than e4m3. The mean shift is small next to its spread,
but it is consistently one-signed: quantisation noise on logits
systematically advantages the already-large logits after softmax.

### #838
**Q:** For paired positive and negative examples of the same content, does FP8 error break the symmetry of their scores, with the verdict being the symmetry-breaking magnitude?
**Verdict:** Zero. Symmetry-breaking RMS = 0.0 against a score RMS of
6.345 — the quantised scores for mirrored content mirror exactly
(the #740 bitwise symmetry, one level up).

### #839
**Q:** How does FP8 error distribute across frequency-like components of a structured signal input, with the verdict being whether error concentrates in high or low components?
**Verdict:** Neither — flat across frequency. Relative cast error of
pure tones at matched amplitude: 3 cycles 0.01141, 40 cycles
0.01078, 120 cycles 0.01078. FP8 has no frequency preference; the
error is a property of the value distribution, not the signal's
spectrum.

### #840
**Q:** Does repeating the same input many times and taking the median output remove FP8 tail events, with the verdict being the tail reduction from median-of-runs if runs vary at all?
**Verdict:** The premise fails for real FP8 and holds only for dithered
FP8. Real runs don't vary (#784: bitwise deterministic), so a median
of runs is the run — tail reduction exactly zero. With
stochastic-rounding passes (which do vary): median-of-9 cuts mean
error 0.2659 → 0.1075 and p999 1.1385 → 0.4589 (~2.5×). The median is
a variance tool; deterministic FP8 has no variance to spend it on.

### #841
**Q:** Are the largest FP8 errors concentrated on inputs that are themselves rare under the data distribution, with the verdict being error tail weight on rare versus typical inputs?
**Verdict:** Yes — 6× on both measures. Inputs from a rare far cluster
(10% of rows, offset +3σ): mean error 0.0873 vs typical 0.0143;
p999 0.3632 vs 0.0606. The mechanism is mundane — the rare rows have
larger magnitudes, and absolute error follows magnitude (#793) — but
the consequence is real: the error tail and the data tail are the
same rows.

### #842
**Q:** Does FP8 error on a token depend on the surrounding context tokens, tested by holding the token fixed and varying context, with the verdict being the context-induced error spread?
**Verdict:** Barely. A fixed token through attention over 16 random
contexts: its output error varies with CV 6.1% (mean 0.001627, max
0.001750). Context moves the token's error by a few percent of
itself — the token's own quantisation dominates; the context is a
rounding error on the rounding error.

### #843
**Q:** How does FP8 error behave at the boundary between two scale regimes when a tensor mixes small and large regions, with the verdict being error in the transition zone versus inside each region?
**Verdict:** No boundary effect beyond the block effect itself. A
32-wide block straddling a 1000× magnitude step (16 small + 16 large
elements, one shared scale): small-region relative error 2.16% vs
large-region 1.86%. The transition zone is just #828's small-element
tax, mildly applied — the small region's values still span enough
binades to stay representable. The catastrophic version needs the
ratio far beyond 1000× or the small region pushed under the floor
(#760).

### #844
**Q:** Is FP8 error larger for outputs that a higher-precision run ranks as most confident, with the verdict being the error-versus-confidence relationship?
**Verdict:** Flat. Max logit error by confidence quintile:
0.328 / 0.364 / 0.344 / 0.366 / 0.366 (correlation +0.116). FP8 does
not preferentially corrupt the outputs a model is sure about — the
error is confidence-blind (which is exactly why #746's worst-element
statistic, not confidence, is the damage predictor).

### #845
**Q:** Does FP8 error preserve pairwise distances between output vectors, with the verdict being distance distortion versus the distortion predicted by the per-element error size?
**Verdict:** Distances survive 25× better than the naive prediction.
Measured mean relative distance distortion 0.00215 vs 0.0530
predicted from per-element error size. Independent per-element errors
cancel in differences — the geometry of the output cloud is nearly
untouched by a quantisation that moves every point by ~4%.

### #846
**Q:** Does FP8 error preserve angles between output vectors even when it moves magnitudes, with the verdict being angular distortion per format?
**Verdict:** Angles are preserved to 0.17°. Mean angular distortion
0.00294 rad (e4m3 cell). Combined with #816 (error ⊥ signal) and
#845, the picture is consistent: FP8 error is a small isotropic
jitter around the true vector, and every *relational* statistic —
distances, angles, rankings-by-margin — inherits the cancellation.

### #847
**Q:** How often do FP8 errors in two layers cancel at the final output versus compound, measured by comparing joint error with each layer alone, with the verdict being the cancellation rate across layer pairs?
**Verdict:** Neither — the cancellation rate is zero and so is the
compounding premium. Joint two-layer error / independent prediction
= 0.999 across 6 draws. Layer errors are independent random vectors;
they add in quadrature (the #747 random walk, seen from the side).

### #848
**Q:** Is there a small set of input patterns that accounts for most catastrophic FP8 errors, found by clustering the worst cases, with the verdict being the share of catastrophes explained by the top clusters?
**Verdict:** One feature explains the catastrophes: input magnitude.
The worst-1% output rows have input row-norm 109.0 vs 19.3 for
typical rows (5.6×) and row-max 21.4 vs 3.7 (5.8×); input kurtosis
is identical (3.03 vs 2.98). There is no exotic catastrophe cluster —
the worst errors are just the biggest inputs, which is #841/#793
stated as a clustering result.

### #849
**Q:** Does FP8 error grow when inputs pass through the same operation twice in a recurrent loop, with the verdict being error per loop iteration and whether growth is stable or runaway?
**Verdict:** Stable random-walk growth, no runaway. 30 iterations of
x → quantise(xW): relative error 0.0269 (step 1), 0.0566 (5),
0.1012 (15), 0.1407 (30) — a 5.2× rise over 30 steps against √30 =
5.5× for a pure random walk. The loop neither corrects nor explodes;
it accumulates independent increments.

### #850
**Q:** At the same mean error, does e4m3 beat e5m2 on downstream task score because of shape rather than size, with the verdict being the task gap after mean error is matched between formats?
**Verdict:** The match point does not exist — and that is the answer.
On the real-weight stack, e5m2 cannot be brought down to e4m3's mean
error by any granularity: rel err e4m3 per-tensor 0.105 (11/64 argmax
flips), e5m2 per-tensor 0.206 (22 flips), e5m2 per-row 0.205
(25 flips). e5m2's floor is ~2× e4m3's error at every granularity
tried, so "same mean error" is unreachable and no shape-versus-size
gap can be isolated. What the data do show: flips scale with rel err
almost exactly proportionally (11 @ 0.105, 22–25 @ 0.205) — the task
gap is fully explained by the size gap, leaving no measured room for
a shape advantage in either direction. (One arm of the first attempt,
e4m3 per-row emulation, degenerated to rel err 1.0 — a harness fault,
discarded; the tensor arms are unaffected. Incident in CAMPAIGN-LOG.)
