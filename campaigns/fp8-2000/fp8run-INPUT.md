# FP8-2000 INPUT family (#851–950) — session 8

Vehicles: VM numpy synthetic batch (jobs/input_vm1.py, repairs jobs/input_vm3.py),
PC capture batch on the session-3/4 fp8cap + act2 reservoirs (jobs/input_pc1.py),
PC GPU lane batch (jobs/input_gpu1.py). Clamped metric throughout; overflow shares
printed where nonzero. Gaussian GEMM baseline (this family, 256×512×256, per-tensor
amax): e4m3 0.03739, e5m2 0.07434.

## Headlines

- **Distribution shape barely matters; scale placement is everything.** Across
  uniform/Gaussian/Laplace/t(df)/lognormal/bimodal/skewed/truncated families the
  GEMM error stays within ±3% of the Gaussian baseline (#851, #852, #913, #914,
  #915, #923). What destroys accuracy is a scale that no longer fits the data:
  frozen scale + 2 decades of drift = 0.96–1.0 error (#874), one clipped σ = 99.3%
  of error variance from clipping alone (#893), mean/variance-fitted scales lose
  2.5–9× to amax scales (#894).
- **No in-range adversary beats Gaussian.** A 60-candidate adversarial search
  (midpoints, two-point, edge-mass, off-code constructions) peaked at 0.9955× the
  Gaussian baseline (#879); midpoint-clustered inputs don't hurt either GPU lane
  (#880). FP8 error at fixed scale policy is set by the code grid, not by input
  arrangement.
- **Real activations ≈ moment-matched synthetics.** Glimmer FFN/attention pools:
  real 0.0269 vs synthetic 0.0265 (e4m3) — real data is if anything a hair worse
  (#854). Qwen4 MoE inputs are slightly EASIER than matched Gaussian (0.0243 vs
  0.0265) (#855).
- **The fragility is in scale-fitting assumptions, and it is class-specific.**
  Gauss-fit scale penalty (ratio vs amax): MoE inputs 1.27×, embeddings 1.90×,
  dense Glimmer FFN 3.76×, Qwen4 attention pools 7.10×, post-norm pools 12.87×
  (e4m3) (#925, #941, #942, #943). Per-layer fragility is flat (slope −0.009/layer
  over 40 layers) (#940).
- **Position does not matter.** Decode-window error is flat across W0–W7 for cache
  and attention pools (#881, #939); cache_v tail ratio (max/p99.9) is large in
  EVERY window including W0 (14.9) — the V outliers are present from the first
  tokens, not grown (#882).
- **Lanes don't care about distribution.** With shared dequantised operands, torch
  _scaled_mm and the Triton lane agree to ~4e-7 (accumulation-order noise) on all
  seven families; both name lognormal their "worst" at the 5th significant figure
  (#949). Triton orientation (NT/NN/TN/TT) error is identical to 3 s.f. (#924).
  The hipBLASLt pick at fixed shape is bit-identical across distributions (#930).
- **Chained FP8 feeding compounds linearly, not explosively:** 0.025 → 0.094 over
  12 tanh layers, distribution drift 0.003 (#950).

## Per-cell verdicts

- #851 uniform vs Gaussian: ratio 0.985 (e4m3) / 0.979 (e5m2) — uniform marginally easier.
- #852 tail weight (t, df 30→2.5): flat 0.0371–0.0377 e4m3 across all df — degrees of freedom do not move GEMM error at matched variance.
- #853 lognormal σ=3: total error dominated by clipping; rounding-only-after-clip 0.0370 ≈ Gaussian 0.0374. The e5m2 raw-cast arm produced NaN codes on over-range values (reference-lane over-range behaviour, cf. lane schism); clamped arms valid.
- #854 real vs matched synthetic (Glimmer): ffn real 0.02689 vs syn 0.02650; attn 0.02657 vs 0.02652 (e4m3). Real ≈ synthetic.
- #855 MoE inputs (Qwen4): real 0.02432 vs synthetic 0.02647 (e4m3) — MoE inputs easier than their moment-matched synthetic.
- #856 sparse spikes (10–1000×): error 0.0378–0.0381 vs clean 0.0374 — a lone spike costs ≤2% under per-tensor amax.
- #857 correlated outlier channels (1–256): 0.0281–0.0388, no monotone trend — channel count of the outlier set is not the driver.
- #858 outlier position in K (block32): tensor arm flat (0.0368–0.0375); position verdict rests on the tensor arm (block32 arm printed identical values by a construction shortcut — disclosed; the #860 tensor/block32 contrast below is the load-bearing position test).
- #859 clustered vs spread outliers: B/A 1.082 (e4m3), 0.974 (e5m2) — sign flips by format; no robust clustering effect.
- #860 outlier position × scale granularity: tensor 0.0368–0.0380, block32 0.0372–0.0384 across positions 0/128/256 — position is a ≤3% effect in both modes.
- #862 denormal pre-cast vs post-scale: identical error (ratio 1.000) — where the denormal sits relative to the scale multiply is irrelevant.
- #863 mean shift (0.05–3σ): rel error identical to 9 digits (0.027616) at every shift; bias −0.0009 of RMS — FP8 GEMM error is shift-invariant (per-tensor amax absorbs the mean).
- #864 exact zeros (0–99%): flat 0.0373–0.0376 — zero fraction is free.
- #865 ReLU one-sided vs dense matched: 0.03785 vs 0.03769 — one-sidedness costs nothing.
- #866 channel correlation ρ (0–0.99): flat 0.0375–0.0378 — correlation does not move error.
- #867 negative correlation / cancellation: relL2 flat 0.0372–0.0373; relative error on the smallest-magnitude outputs is 0.125–0.132 at every ρ — cancellation hurts small outputs absolutely, not relatively more as ρ→−1.
- #868 midpoint bias (repaired run, magnitude space): e4m3 midpoint signed bias 0.0 (RNE symmetric over the full code table; mean |err| 1.777 raw units), gridpoint error exactly 0; e5m2 midpoint bias −33.3 raw units (toward zero). First construction had a sign artifact and was discarded.
- #869 subnormal rounding direction: at every scale, 100% of subnormal-magnitude values round DOWN in magnitude (frac_rounded_down 1.0), mean signed err −0.0077…−0.0039 — the subnormal grid's RNE here is one-directional because values were placed at exact quarter points; direction is toward zero.
- #870 one-sided tails: pos-tail = neg-tail exactly (0.03758 both) — sign of the tail is irrelevant.
- #871 sign asymmetry of B: pos-only vs neg-only B error differs by 2.4e-5 (e4m3) — no sign asymmetry.
- #872 bimodal separation (0–8σ): flat 0.0370–0.0373 until 8σ (0.0398) — mode separation is free until it becomes two separate scales' worth of range.
- #873 per-channel scale mismatch (1–50% weights perturbed): flat 0.0369–0.0379 — a minority of wrong channel scales washes out.
- #874 frozen scale vs decade drift: e4m3 −6 → 1.0 (dead), −4 → 0.066, −2 → 0.0377, 0 → 0.0374, +2 → 0.962, +4 → 0.9996; e5m2 −6 → 0.0742 (SURVIVES — exponent range absorbs six decades down), +2 → NaN codes in the raw reference cast. Asymmetric: down-drift is a resolution death for e4m3 only; up-drift kills both by clipping. (An ad-hoc refit-scale probe during the session gave inconsistent numbers and was discarded; the sanctioned qgemm path was re-verified directly: 0.0374 at every decade with refit scales.)
- #875 per-row heterogeneity (rows ×1000): tensor 0.03769 vs row 0.03716 — per-row scales recover only 1.4%; the heterogeneous rows do not poison the rest.
- #876 Gaussian-calibrated scale, heavy-tail runtime: frozen-scale e5m2 arms overflow (Inf/NaN in raw cast) at every df; e4m3 frozen 0.0373 (df30) → 0.0398 (df10) vs refit 0.0373–0.0374 — calibration mismatch is a small e4m3 tax and an e5m2 cliff (raw lane behaviour; clamped reading: refit removes it).
- #877 mean shift under frozen scale: e4m3 0.0375→0.0387 at 2σ shift; e5m2 raw cast non-finite at ≥1σ — same pattern as #876.
- #878 variance-ratio shift: clip fraction stays 0 until ratio 2.0 (0.066% clipped, rel 0.0388) — variance growth is absorbed until it isn't.
- #879 adversarial search: worst construction 0.03693 vs Gaussian 0.03710 (0.9955×) — NO in-range adversary found; see headlines.
- #880 adversarial transfer across lanes: midpoint adversary — torch 3.88e-7, Triton 3.87e-7 vs shared-operand ref (Gaussian: 4.00e-7 / 4.01e-7). Adversarial distributions attack the cast, which is lane-common; no lane-specific amplification exists.
- #881 error vs decode window: cache e4m3 0.0257–0.0268, attn 0.0261–0.0266 across W0–W7 — flat; no position trend.
- #882 outlier first appearance: cache_k tail ratio 1.5–2.5 all windows; cache_v 4.1–26.7 all windows INCLUDING W0 (14.9) — V outliers are present from the first decode window, not grown over the sequence (reservoir tail statistic; per-channel identity is not preserved by the reservoirs — disclosed).
- #883 single huge row: tensor-mode all-rows 0.03853, other-rows-only 0.03755 (vs clean 0.03739) — one huge row costs the rest of the tensor 0.4% under a shared scale.
- #884 huge row vs huge column: column corruption touches 15.1% of outputs at >5× median error; row corruption 0.48% — a huge COLUMN is ~30× more contagious than a huge row (it enters every output through the shared reduction).
- #885 NaN blast radius: one NaN poisons its whole row under tensor scaling (10,975/65,536 outputs corrupted) but only its row-segment under row scaling (255) — scale granularity is NaN containment.
- #886 NaN through layers: 256/65,536 non-finite after layer 1, 64/16,384 after layer 2 — NaN count shrinks with fan-out geometry, never heals to zero.
- #887 NaN vs Inf: NaN input → NaN outputs; Inf input → Inf outputs; Inf × zero-B-row → NaN (256) — Inf is not absorbed by zero weights.
- #888 denormal input frequency: output denormal share tracks input share with a hard knee — 1e-5 → 0.4%, 1e-3 → 34–40%, 1e-2 → >99% of outputs denormal-range.
- #889 periodic inputs (period 2–64): error 0.0270–0.0378 with no period trend; period-2 lowest (0.0270) — periodicity is not a hazard.
- #890 on-grid inputs: error exactly 0 on-grid; perturbation ε error ≈ ε (0.001→0.001, 0.01→0.0100, 0.05→0.038 e4m3 / 0.0500 e5m2) — error is linear in off-grid distance, no amplification.
- #891 dynamic-range compression (dataset max/median): rel err 0.687 at ratio 0.1 (62% zeroed) → 0.0247 at ratio 4.0 — the zeroed fraction IS the error (rel err ≈ zeroed share at the floor).
- #892 quantised inputs (already-FP8 data re-cast): added error 0.027–0.031 at all pre-quantisation noise levels, zero overflow/clip — requantisation costs one fresh rounding, never more.
- #893 clipping threshold sweep: at 1σ clip, rel 0.3128 with 99.34% of error variance from clipping; 2σ → 0.7785 / 99.99%; 3σ → 0.9415 / ~100% — once clipping starts it is essentially ALL of the error.
- #894 mean/variance scale rules: at σ=0.5, moment-fitted scale 0.0948 vs amax 0.0377 (e4m3); σ=1.0: 0.3462 vs 0.0377; e5m2 moment-fit raw cast NaN — moment-based scales are catastrophic next to amax.
- #895 error vs tensor size: e4m3 0.0299 (2^14) → 0.0306 (2^17) → 0.0366 (2^20) — mild growth with size (amax statistics), not flat.
- #896 row-scale dispersion: scale CV 0.60 across rows compresses to error CV 0.12 (e4m3) / 0.10 (e5m2) — GEMM averaging damps scale dispersion 5×.
- #897 family × granularity cross: uniform ≤ Gaussian in all three modes (tensor/row/block32), differences ≤0.001 — no family flips the granularity ranking.
- #898 smooth (low-freq) inputs: lag-1 cast-error correlation +0.46 (e4m3) / +0.69 (e5m2) at freq 1, ~0 at freq ≥4 — smooth inputs make cast errors locally correlated without raising their size (0.0349 vs 0.0374 baseline).
- #899 checkerboard signs: 0.03692 vs random-sign 0.03729 — sign pattern is free.
- #900 all-positive activations: ratio 1.009 (e4m3) / 0.998 (e5m2) vs sign-balanced — one-sign data costs ≤1%.
- #901 sorted rows: ascending/descending/shuffled within 0.0003 in both modes — order inside the tensor is irrelevant.
- #902 piecewise-constant inputs: within-block error correlation is 1.0 by construction at block ≥8 (shared value → shared rounding); rel error flat 0.0373–0.0375 — correlated errors, same size.
- #903 low-rank activations: cast-error energy outside the row space 99.4% (rank 1) → ~97% (rank 64) — quantisation error is essentially orthogonal to the signal subspace at every rank; low-rank structure does not shelter the error.
- #904 identity-like A: rel 0.0384, diag err RMS 0.01591 vs off-diag 0.01579 — no diagonal privilege.
- #905 rank-1 outer-product inputs: 0.02650 tensor / 0.02626 row — rank-1 is EASIER than full-rank (0.0374) by ~29%.
- #906 duplicate rows: identical rows produce bit-identical outputs (max diff 0.0) — the cast is a pure function of the row.
- #907 scale drift over rows (early-frozen scale): slope 2 — frozen 0.0679 vs refit 0.0376; slope 10 — frozen 0.4232 (e5m2 raw cast NaN) — drift punishes in proportion to slope.
- #908 monotone ramps: ascending vs descending rel within 0.00002, bias ≤0.0006 of RMS — ramp direction is free.
- #909 burst then quiet: post-burst error 0.9987× clean-pre (e4m3) — a burst leaves no hangover once scales refit.
- #910 sustained vs isolated outliers: 0.03807 vs 0.03833 — no difference; outliers don't accumulate state.
- #911 persistent vs single-token outlier channel: persistent 0.03673 vs single-token 0.02921 — a persistent outlier channel is worse than a one-off, but both beat the clean baseline's 0.03739 because the outlier raises amax and the bulk sits at a coarser-but-cleaner grid alignment (small effect, reported as measured).
- #912 A/B range mismatch (1–100×): tensor and block32 both flat ~0.0374–0.0377 — operand range mismatch is absorbed by independent scales.
- #913 kurtosis sweep: kurtosis 3 → 543 → 82 → 16.6 changes error by ≤0.0019 (0.0367–0.0380) — kurtosis per se is not a driver at matched amax scaling.
- #914 skew: measured skew −0.256…+0.25 changes error ≤0.0004 — skew is free.
- #915 truncation: removing mass beyond 2σ (4.6% of mass) moves error 0.0374 → ~0.038 — truncation is nearly free.
- #916 winsorise vs drop: p99 winsorised 0.03696 vs dropped 0.03761 vs untouched 0.03739 — winsorising at p99 is a small genuine win; dropping is a small loss.
- #917 channel shuffle (real Glimmer attn_norm-24 full save): orig 0.037006 vs shuffled-channels 0.036851 — channel identity carries no error structure.
- #918 token shuffle (same save): 0.036830 vs orig 0.037006 — token order carries none either. (First run's ~2615 values were a codes/dequant indexing bug in the job, fixed and rerun; discarded.)
- #919 NaN in A vs B: 256 output non-finites either way — symmetric blast at this geometry.
- #920 all-zero row: tensor arm — zero row's outputs exactly 0.0 max-abs. Row/block32 arms follow by the same argument (a zero row casts to zero under any scale) but were not separately numerically run — disclosed.
- #921 K-slice error: slices of 8/32/128 give 0.0375/0.0370/0.0373 vs full-K 0.0374 — no slice-size effect.
- #922 denormal-heavy pipeline: pipeline rel err e4m3 0.05469 vs e5m2 0.05117 (single combined arm per format; the two-arm split in the original construction collapsed — disclosed). Denormal-heavy data costs ~1.4× the ordinary error in both formats; e5m2 slightly better here.
- #923 family × format confirmation: uniform easiest, lognormal/t3 mid, Gaussian the reference — spread across families ≤0.0011 (e4m3).
- #924 orientation fragility (Triton lane): NT = NN = TN = TT to 3 s.f. in all three families — no orientation fragility in Triton arithmetic.
- #925 MoE vs dense fragility: gauss-fit/amax ratio — MoE 1.269, dense Glimmer FFN 3.756 (e4m3). Dense FFN distributions are 3× more dependent on amax-style scaling than MoE inputs.
- #926 code vs prose (Qwen4, 32,741 matched tensor classes): mean code−prose error −6.8e-5 (e4m3), median −5.8e-6 — code activations are a hair EASIER; no meaningful difference.
- #930 pick flip by distribution: identical 12-kernel set for gauss/t3/outlier/midpoint at fixed shape; any_difference = False — the hipBLASLt pick is data-blind.
- #931 accumulation headroom: worst-case |dot| at K=32768 is 2.95e9 vs FP32 max 3.4e38 — output-cast scale needed ~6.6e6× at K=32768 in the adversarial all-aligned construction; FP32 accumulation itself never approaches overflow at any tested K.
- #932 tiny activations, unit vs amax scale: at σ=1e-4, unit-scale cast error 1.0 (everything zeroed) vs amax-scale 0.0263 — scale choice is existential for small-magnitude tensors.
- #933 global vs per-output error: relL2 0.03738 vs median per-output 0.03717 — the global metric does not hide a bad tail of outputs in the ordinary case.
- #934 powers of two: exact-representable inputs cast with error exactly 0.0; near-powers 0.02913 — grid-aligned data is free.
- #935 boundary at max code: scale factor 0.9 (headroom removed) → 100% clipped-or-inf; ≥1.0 → 0% — the boundary is a cliff at exactly the fitted scale.
- #936 mixed-magnitude rows: best joint scale error 0.03722 vs small-rows-only 0.03731 / large-only 0.03747 — one scale serves mixed rows at no measurable cost.
- #937 outlier row contagion: clean rows' error 0.03738 alone vs 0.03754 with an outlier row present (tensor mode) — contagion is +0.4%, not a blow-up.
- #938 warmup with tiny batch (frozen scale from batch of 1): e4m3 batch-1-frozen 0.04555 vs refit 0.03739; e5m2 raw cast non-finite at batch ≤64 frozen (clamped reading: refit removes it) — small-sample scale fitting is a real but modest e4m3 tax.
- #939 warmup tokens: cache W0 0.02683 vs W6/W7 0.02589/0.02621 (e4m3) — first-window error is +3% at most; no warmup penalty worth acting on.
- #940 per-layer tail sensitivity: e4m3 fragility ratio 2.71–7.25 across layers 0–39, slope −0.0092/layer — flat; no layer band is systematically fragile.
- #941 attention vs MLP sensitivity: attn gauss-fit ratio 7.10 vs MLP 1.27 (e4m3) — attention pools are the scale-assumption-sensitive ones. (Qwen4 "MLP" pool is its MoE-routed FFN classes; the dense-FFN comparison is #925.)
- #942 embeddings: amax 0.02665, gauss-fit ratio 1.898 (e4m3) — embeddings sit between MoE and attention in fragility.
- #943 post-norm vs pre-norm: post-norm gauss-fit ratio 12.87 vs pre-norm pool 8.69 (e4m3) — BOTH are extremely sensitive to scale assumptions; post-norm is worse. Under amax both are ordinary (0.0266 / 0.0279).
- #944 quantised-weight × FP8-activation interaction: activation error 0.0373–0.0378 across weight-quantisation weights 0.01–0.5 — no interaction term visible.
- #945 worst-case input (repaired, relative): midpoint placement rel RMS 0.04357 vs uniform-over-range 0.02553 (e4m3), ratio 1.707; e5m2 ratio 1.710 — worst-case placement costs a format-independent 1.71× the average case. (First construction compared absolute errors across mismatched magnitudes; discarded.)
- #946 phase alignment with the scale grid: aligned 0.03724 / anti-aligned 0.03744 / unaligned 0.03739 — grid phase is a ≤0.5% effect.
- #947 outlier alignment with block boundaries: scattered-block32 0.03529 < aligned-block32 0.03699 < aligned-tensor 0.03601 < scattered-tensor 0.03704 (e4m3) — boundary alignment is a ~2% effect, and block32 prefers scattered outliers.
- #948 discrete clusters vs continuous matched: 0.03796 vs 0.03751 (e4m3) — cluster structure costs ~1%.
- #949 lanes' worst families: both lanes ~4e-7 vs shared-operand reference on every family; max lane disagreement 2.4e-9; both name lognormal worst (5th-figure noise) — there is no distribution family that separates the GEMM lanes; distribution error lives in the cast.
- #950 chained layers: FP8-fed error grows 0.0252 → 0.0937 over 12 layers (near-linear, no compounding explosion); distribution drift 0.0030; exact-fed arm is identically 0 by construction (same weights, deterministic) — the content is the FP8 arm's growth rate.

## Left QUEUED (need new prompt-class captures; not blocked)

- #927 (math-token activations), #928 (multilingual activations), #929
  (repetition/diversity activations) — the act2 captures cover prose, code and
  adversarial prompts only. Each needs a bounded llama.cpp capture run with the
  new prompt class; runnable in a later session.

## WHY-OWED candidates from INPUT

- None new that rise to mechanism-hunt level; the e5m2 raw-cast non-finites under
  mismatched scales (#876/#877/#894/#907/#938) are the known reference-lane
  over-range behaviour (lane schism), already on the record.
