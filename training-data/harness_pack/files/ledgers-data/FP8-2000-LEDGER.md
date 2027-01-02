0001 | FMT | DONE | Code census of the 256 patterns (both signs): E4M3-STD - 224 normal, 14 subnormal, 2 zero, 2 Inf, 14 NaN (240 finite incl. zeros); E4M3FN - 238… — fp8run-FMT.md#1
0002 | FMT | DONE | 26.2% of e4m3fn codes never produced by full Glimmer weights (67/256); only 22.05% of codes below 1 vs 99.9987% of weights - fp8run-FMT.md#2
0003 | FMT | DONE | E5M2 carries 3 NaN payloads per sign (6 patterns, 2 payload bits); E4M3FN carries 1 NaN pattern per sign with 0 payload bits. An exact fp32 round… — fp8run-FMT.md#3
0004 | FMT | DONE | best e4m3 bias on Glimmer weights = 8 (rel RMS 0.028113 vs 0.033801 at bias 7, 0.051184 at bias 6) - fp8run-FMT.md#4
0005 | FMT | DONE | no bias in 10-20 changes overflow (0) or total error (identical to 8 dp); three-way tie at 14/15/16 - fp8run-FMT.md A1 #5
0006 | FMT | DONE | Hypothetical e3m4 (bias 3, FN convention): max finite 30.0, min subnormal 0.015625 (2^-6), 254 finite codes. Near 1.0 its step is 0.0625 vs e4m3's… — fp8run-FMT.md#6
0007 | FMT | DONE | Hypothetical e6m1 (bias 31, FN convention): max finite 4.295e+09 (2^32), min subnormal 4.657e-10 (2^-31), 254 finite codes - range extends to 2^32 vs… — fp8run-FMT.md#7
0008 | FMT | DONE | Hypothetical e2m5 (bias 1, FN convention): max finite 7.75, min subnormal 0.03125 (2^-5) - and the catch: with bias 1 its smallest NORMAL is 1.0, so… — fp8run-FMT.md#8
0009 | FMT | DONE | NO - no-Inf variant changes error by exactly 0.000000 on 86.1B weights; 7 extra top magnitudes serve values that never occur - fp8run-FMT.md#9
0010 | FMT | DONE | saturation count change 0 on both models - no activation reaches the e5m2 Inf slot - fp8run-FMT.md A1 #10
0011 | FMT | DONE | every lane: +0 -> 0x00, -0 -> 0x80, sign preserved, never nonzero (torch-gpu/cpu, Triton, hip-intrinsic, both formats) - fp8run-FMT.md#11
0012 | FMT | DONE | Step at 1.0: e4m3 0.0625 below / 0.125 above; e5m2 0.125 below / 0.25 above. Smallest resolvable step at one (from below): e4m3 0.0625 vs e5m2 0.125… — fp8run-FMT.md#12
0013 | FMT | DONE | e4m3 wastes fewer top-end codes: above-max share Glimmer 11.81% vs e5m2 17.34%, Qwen4 3.15% vs 12.90% (weights scope) - fp8run-FMT.md#13
0014 | FMT | DONE | Under round-to-nearest-even, magnitudes at or below half the smallest subnormal collapse to zero: e4m3 (both variants) threshold 2^-10 =… — fp8run-FMT.md#14
0015 | FMT | DONE | doubling point sits in the densest octave both models: mass at jump 0.108 QW / 0.181 GL - fp8run-FMT.md A1 #15
0016 | FMT | DONE | Relative step is identical in every normal binade of a format (it depends only on mantissa position), so the worst normal binade ties all of them:… — fp8run-FMT.md#16
0017 | FMT | DONE | No crossover exists. bf16's relative step in its normal range is 2^-8..2^-7 (0.39-0.78%); e4m3's is 2^-4..2^-3 (6.25-12.5%) - e4m3's step exceeds… — fp8run-FMT.md#17
0018 | FMT | DONE | Glimmer middle-90% of weights spans 2^-11.23..2^-4.30, served by 16.5% of e4m3fn codes - fp8run-FMT.md#18
0019 | FMT | DONE | 47 of 124 e5m2 magnitude codes (37.9%) serve the middle 90%; decile->binade map recorded - fp8run-FMT.md A1 #19
0020 | FMT | DONE | no lane preserves NaN payloads: torch canonicalises to m=all-ones, Triton to 0x7F/0x7E, hip-intrinsic to sign-set patterns; hipBLASLt/rocBLAS have no conversion API; Vulkan not measured - fp8run-FMT.md#20
0021 | FMT | DONE | 0 lanes preserve the sNaN/qNaN distinction - all canonicalise both to the same NaN code - fp8run-FMT.md#21
0022 | FMT | DONE | NaN sign-symmetric in torch + Triton; one asymmetry: hip-intrinsic mapped +NaN to the sign-set pattern (test vector) - fp8run-FMT.md#22
0023 | FMT | DONE | FN vs standard e4m3 finite census differs by 14 codes: the E=15 row, M=0..6, both signs (patterns ['0x78', '0x79', '0x7a', '0x7b', '0x7c', '0x7d',… — fp8run-FMT.md#23
0024 | FMT | DONE | Largest finite / smallest subnormal: E4M3-STD 122,880, E4M3FN 229,376, E5M2 3,758,096,384. Both e4m3 variants are far more underflow-extended… — fp8run-FMT.md#24
0025 | FMT | DONE | e5m2 over-range: torch -> Inf, Triton -> saturate 57344, hip-intrinsic -> saturate; no lane wraps; Triton clamps even true Inf - fp8run-FMT.md#25
0026 | FMT | DONE | e4m3fn over-range: torch -> NaN code above the 464 midpoint, Triton + hip-intrinsic saturate to 448; hip maps true Inf to NaN code - fp8run-FMT.md#26
0027 | FMT | DONE | Yes - quantising twice is idempotent in VALUE in all three variants: over a 60,000-sample random sweep per format the second pass changed the value 0… — fp8run-FMT.md#27
0028 | FMT | DONE | both legs: e5m2-then-e4m3 loses less (weights 0.0569/0.0528 vs 0.0691/0.0691; activations 0.0529/0.0525 vs 0.0692/0.0686) - fp8run-FMT.md A1 #28
0029 | FMT | DONE | The fp32 -> e4m3 -> fp16 -> e4m3 chain changes NOTHING versus the direct round trip: every e4m3 value (both variants, verified exhaustively over all… — fp8run-FMT.md#29
0030 | FMT | DONE | e4m3 with e5m2 bias catastrophic: window [7.6e-06,1.75], saturates 5.52% QW / 15.17% GL, relRMS 0.453/0.729 vs 0.0265 - fp8run-FMT.md A1 #30
0031 | FMT | DONE | e5m2 at e4m3 bias: window 256x too high; underflow-to-zero Qwen4 3.986%, Glimmer 22.90% (vs 0.0106% / 0.0917% at proper bias) - fp8run-FMT.md#31
0032 | FMT | DONE | full Glimmer weights: e4m3fn 67 codes unused (189/256 produced), e4m3std 67, e5m2 94 - fp8run-FMT.md#32
0033 | FMT | DONE | Qwen4 pool codes produced: e4m3fn 195/256 (61 unused), e5m2 163/256 (93 unused), sample-based upper bounds - fp8run-FMT.md A1 #33
0034 | FMT | DONE | YES ties-to-even in every measured lane at all interior e4m3 midpoints (non-RNE 0); top midpoint 464 -> 448 everywhere - fp8run-FMT.md#34
0035 | FMT | DONE | YES ties-to-even in every measured lane at all interior e5m2 midpoints (246, non-RNE 0); top midpoint diverges by convention (torch Inf, Triton saturate) - fp8run-FMT.md#35
0036 | FMT | DONE | At the largest-subnormal / smallest-normal boundary the halfway value rounds UP to the smallest normal in both formats: the subnormal side carries an… — fp8run-FMT.md#36
0037 | FMT | DONE | Top-boundary halfway points: E4M3-STD 248.0 (above max finite 240), E4M3FN 464.0 (above 448), E5M2 61440.0 (above 57344). At the exact tie the two… — fp8run-FMT.md#37
0038 | FMT | DONE | Seeded simulation, 1M-sample weight-like ensembles, e4m3FN. Gaussian (sigma 0.05): deterministic RNE mean signed error -4.10e-07, mean abs error… — fp8run-FMT.md#38
0039 | FMT | DONE | Largest input magnitude still rounding to a finite value (supremum): E4M3-STD 248.0, E5M2 61440.0 - beyond those midpoints finite inputs round to… — fp8run-FMT.md#39
0040 | FMT | DONE | Smallest input magnitude still rounding to a nonzero value: any magnitude strictly above half the smallest subnormal - e4m3 (both variants) above… — fp8run-FMT.md#40
0041 | FMT | DONE | subnormal outputs: Glimmer e4m3fn 75.33% of outputs (87.72% of mass below smallest normal), e5m2 0.546%; Qwen4 28.00% / 0.067% (weights scope) - fp8run-FMT.md#41
0042 | FMT | DONE | NO - FTZ on Glimmer e4m3 weights: rel RMS 0.033801 -> 0.222875; added error 0.2203 is ~8.5x the baseline activation error - fp8run-FMT.md#42
0043 | FMT | DONE | e5m2 FTZ on Qwen4 activations adds +0.00000000 relRMS (0.72% subnormal mass) - distribution-dependent, cf #42 - fp8run-FMT.md A1 #43
0044 | FMT | DONE | No exponent-parity pattern exists. Relative step inside a binade is exactly 2^-m / (1 + mantissa/2^m) - a function of mantissa position only,… — fp8run-FMT.md#44
0045 | FMT | DONE | most common mantissa m=1 (23.80%), least all-ones m=7 (3.06% vs 12.5% uniform; excess -76% relative) - no rounding attraction - fp8run-FMT.md#45
0046 | FMT | DONE | Glimmer e5m2 exponent fields 0-23 only; 7 of 31 finite rows dead; zero overflow-to-Inf - fp8run-FMT.md A1 #46
0047 | FMT | DONE | e4m3 signed-error split. Under a uniform input density over the format's range the mean signed error is EXACTLY 0 (verified interval by interval:… — fp8run-FMT.md#47
0048 | FMT | DONE | corr(sign(x), sign(err)) = -0.0452 - no usable correlation; errors lean toward zero symmetrically - fp8run-FMT.md A1 #48
0049 | FMT | DONE | Exactly symmetric in the format definitions: all three variants allocate codes sign-symmetrically and round-to-nearest-even is sign-symmetric, so… — fp8run-FMT.md#49
0050 | FMT | DONE | Exactly equal on both sides in every variant: E4M3-STD 119 positive / 119 negative finite nonzero codes; E4M3FN 126 / 126; E5M2 123 / 123.… — fp8run-FMT.md#50
0051 | FMT | DONE | no lane drops the sign: -Inf and -NaN keep the sign bit in every lane and format; payloads dropped everywhere - fp8run-FMT.md#51
0052 | FMT | DONE | E5M2 wins the post-softmax band ~13x (relRMS 0.050/0.052 vs e4m3fn 0.685/0.747) - band lives in e4m3fn's subnormal desert - fp8run-FMT.md A1 #52
0053 | FMT | DONE | rotary band (Glimmer coefficients, 1,048,576 values): e4m3fn RMS err 0.012987 vs e5m2 0.025284 - e4m3 wins 1.95x in every band - fp8run-FMT.md#53
0054 | FMT | DONE | norm-gain band: e4m3 err 0.02605 Glimmer / 0.02650 Qwen4 vs e5m2 0.05194 / 0.05273 - e4m3 lower ~2x on both - fp8run-FMT.md#54
0055 | FMT | DONE | Glimmer embedding band: e4m3 err 0.02689 vs e5m2 0.05286 - e4m3 lower by 1.97x - fp8run-FMT.md#55
0056 | FMT | DONE | Constructed exactly: for every e4m3FN code, inputs approaching the next code from below with a lengthening run of ones under the cut point (distance… — fp8run-FMT.md#56
0057 | FMT | DONE | e5m2 at its bias boundary (value 1.0): the absolute step doubles across it, 0.125 below -> 0.25 above. For inputs adjacent to the boundary (x near… — fp8run-FMT.md#57
0058 | FMT | DONE | e4m3 exact-hit share by layer type: embed/head/norm ~5.4% vs projection tensors ~1.3-1.4% (Glimmer); Qwen4 norm 4.51% down to moe_gate 0.60% - fp8run-FMT.md#58
0059 | FMT | DONE | exact-representable share ~0.000-0.003% nearly everywhere; state 1.705%, KV-cache nonzero 0.38-0.78% - fp8run-FMT.md A1 #59
0060 | FMT | DONE | precision dominates: trading a mantissa bit for an exponent bit (e5m2 split) worsens embedding error ~2x on both models - fp8run-FMT.md#60
0061 | FMT | DONE | precision dominates on attention outputs: bit-traded e4m3 0.0263/0.0265 vs e5m2 0.0530/0.0528, zero overflow - fp8run-FMT.md A1 #61
0062 | FMT | DONE | both legs, clamped metric: e4m3 best general split weights+activations; e3m4 wins range-fitting roles (attn_linear, KV); e1m6 finite-only wins were an overflow artifact - fp8run-FMT.md A1 #62
0063 | FMT | DONE | K wants e3m4 both models (0.0133/0.0134); V: e3m4 Glimmer (0.0136), e4m3fn Qwen4 (0.0267, V range overflows e3m4 window) - fp8run-FMT.md A1 #63
0064 | FMT | DONE | MoE best split identical for gate/up/down: e4m3 (0.029432 / 0.029309 / 0.029401 rel RMS on Qwen4) - fp8run-FMT.md#64
0065 | FMT | DONE | In the sigmoid band (0,1) e4m3's step is exactly half of e5m2's in every binade: [0.5,1) 0.0625 vs 0.125; [0.25,0.5) 0.03125 vs 0.0625; [0.125,0.25)… — fp8run-FMT.md#65
0066 | FMT | DONE | density predicts local error only in e4m3fn's subnormal tail; normal-range density and error both constant by construction - fp8run-FMT.md A1 #66
0067 | FMT | DONE | e4m3fn headroom waste on Glimmer: 11.81% of codes (30/254) sit above the largest weight (34.25) - fp8run-FMT.md#67
0068 | FMT | DONE | e5m2 floor waste 0 codes (0.0%) - smallest nonzero activation 1.32e-09 is below the smallest positive code - fp8run-FMT.md A1 #68
0069 | FMT | DONE | Under the saturating conversion rule (the reference behaviour, and torch's float8_e4m3fn), the FN NaN pattern S.1111.111 is NEVER produced by… — fp8run-FMT.md#69
0070 | FMT | DONE | disagreement list empty: byte 0x7E reads back 448.0 and 0x7F reads NaN in torch and Triton alike - fp8run-FMT.md#70
0071 | FMT | DONE | Reading the same byte as e4m3FN vs e5m2: worst numeric disagreement is 56992.0 at pattern 0x7b (e4m3FN 352.0 vs e5m2 57344.0); 6 patterns disagree on… — fp8run-FMT.md#71
0072 | FMT | DONE | 14 byte patterns change value between the FN and standard e4m3 variants: ['0x78', '0x79', '0x7a', '0x7b', '0x7c', '0x7d', '0x7e', '0xf8', '0xf9',… — fp8run-FMT.md#72
0073 | FMT | DONE | Every finite value of every variant is exactly representable in float16 (verified exhaustively): E4M3-STD 240/240, E4M3FN 254/254, E5M2 248/248… — fp8run-FMT.md#73
0074 | FMT | DONE | Every finite value of every variant is also exactly representable in bfloat16 (verified exhaustively): 240/240, 254/254, 248/248 - 100% each. bf16's… — fp8run-FMT.md#74
0075 | FMT | DONE | expansion length predicts nothing: cross-lane disagreement rate 0 among finite in-range values; all disagreement is at the range boundary - fp8run-FMT.md#75
0076 | FMT | DONE | e5m2 -> fp32 -> e4m3 vs direct e5m2 -> e4m3: 0 mismatched values over the full e5m2 code set (both e4m3 variants). The fp32 landing is exact for… — fp8run-FMT.md#76
0077 | FMT | DONE | e4m3 -> fp32 -> e5m2 vs direct e4m3 -> e5m2: 0 mismatched values over the full e4m3 code set (FN; standard variant also 0). Same reason: fp32… — fp8run-FMT.md#77
0078 | FMT | DONE | Adding two representable values exactly and rounding the sum back IS quantising the exact sum once - the two procedures are the same operation, so… — fp8run-FMT.md#78
0079 | FMT | DONE | Same identity for products: rounding the exact product back once is quantising the exact product once; extra error exactly 0 over every finite code… — fp8run-FMT.md#79
0080 | FMT | DONE | e5m2 products overflow the format's finite range for 2048 of 15129 positive magnitude pairs (13.5%) and round to infinity past the 61,440 midpoint… — fp8run-FMT.md#80
0081 | FMT | DONE | Seeded simulation (300 random dots of e4m3-representable factors, K=4096, fp32 accumulation under serial / reversed / pairwise-tree /… — fp8run-FMT.md#81
0082 | FMT | DONE | Powers of two are exact across each format's full exponent span and fail first exactly at its edges: E4M3-STD 2^-9..2^7 (fails at 2^8, the Inf… — fp8run-FMT.md#82
0083 | FMT | DONE | Signed errors on thirds and tenths: 1/3 -> e4m3 0.34375 (+0.01042), e5m2 0.3125 (-0.02083); 1/10 -> e4m3 0.1015625 (+0.00156), e5m2 0.09375… — fp8run-FMT.md#83
0084 | FMT | DONE | At every normal power of two the step above is exactly twice the step below (e.g. at 1.0 in e4m3: 0.0625 below, 0.125 above) - the asymmetry factor… — fp8run-FMT.md#84
0085 | FMT | DONE | Relative gap (next step / value): at the smallest normal e4m3 0.125 vs e5m2 0.25; at 1.0 e4m3 0.125 vs e5m2 0.25; at the largest finite (gap below /… — fp8run-FMT.md#85
0086 | FMT | DONE | ideal e4m3 bias offset for Glimmer weights = +1 by measurement (bias 8, err 0.028113); naive window-centring (~+7) refuted by bias-15 measurement - fp8run-FMT.md#86
0087 | FMT | DONE | ideal bias undefined: total error identical to 8 dp at every bias 10-20; bias only picks which tiny values flush - fp8run-FMT.md A1 #87
0088 | FMT | DONE | e4m3-at-e5m2-bias hybrid: clipping 0 -> 178,560 values (Glimmer) / 130,264 (Qwen4); rel RMS 0.0338 -> 0.2399 on Glimmer - fp8run-FMT.md#88
0089 | FMT | DONE | e5m2-with-e4m3-bias zero-collapse 749 -> 139,402 (+138,653, ~186x) on Glimmer's smallest classes - fp8run-FMT.md A1 #89
0090 | FMT | DONE | Seeded simulation (1M Gaussian values sigma 0.05, blocks of 128, e4m3FN): single per-tensor quantisation RMS error 1.321e-03; per-block quantisation… — fp8run-FMT.md#90
0091 | FMT | DONE | Seeded simulation, per-block-128 scales, e4m3FN data. Regime (a) realistic weight scales (data sigma 0.05, median scale 3.1e-04): 100% of the scales… — fp8run-FMT.md#91
0092 | FMT | DONE | e4m3 single-bit flips in stored weights (over all finite codes): mantissa-LSB flip mean |delta| 3.5556 (max 32.0, mean relative 0.107, 2 flips land… — fp8run-FMT.md#92
0093 | FMT | DONE | e5m2 single-bit flips in stored activations: sign flip mean |delta| 5813.68 (always exactly 2|v|, mean relative 2.0 by construction); exponent-LSB… — fp8run-FMT.md#93
0094 | FMT | DONE | worst single code 0xB9 (-1.125) in e4m3fn ffn_norm-24: corrupting it costs 0.0205 output delta vs 0.0151 for all quantisation - fp8run-FMT.md A1 #94
0095 | FMT | DONE | monotonicity breaks: 0 in every measured lane, both formats, both sign halves (sign-magnitude order exact) - fp8run-FMT.md#95
0096 | FMT | DONE | Integer byte order matches numeric order for all positive finite values in every variant (violations: []) and is exactly REVERSED for negatives… — fp8run-FMT.md#96
0097 | FMT | DONE | P(e5m2 beats e4m3fn per-value) = 0.024 overall; 0.991 below 2^-10, 0.000 at/above 2^-6 - fp8run-FMT.md A1 #97
0098 | FMT | DONE | Distinct values strictly between zero and the smallest normal, per sign: e4m3 7, versus 8 normal values in the next binade (ratio 7:8); e5m2 3 versus… — fp8run-FMT.md#98
0099 | FMT | DONE | Finite share of the 256-code space: E4M3-STD 240 codes (93.75%, non-finite spend 6.25%); E4M3FN 254 (99.21875%, spend 0.78125%); E5M2 248 (96.875%,… — fp8run-FMT.md#99
0100 | FMT | DONE | Reserving a single NaN code would free: E4M3-STD 13 codes (of 14 NaN patterns), E4M3FN 1 (of 2), E5M2 5 (of 6). The standard e4m3 pays the most for… — fp8run-FMT.md#100
0101 | FMT | DONE | all lanes substitute a canonical NaN on the round trip (torch e4m3fn 0x7FF00000, Triton 0x7FC00000, torch e5m2 0x7FE00000); no payload survives - fp8run-FMT.md#101
0102 | FMT | DONE | Inf is changed at the cast stage, never in the GEMM: torch e4m3fn -> NaN code, e5m2 -> Inf code, Triton clamps to max finite; _scaled_mm propagates it to a NaN output row - fp8run-FMT.md#102
0103 | FMT | DONE | NO contamination (torch-gpu, both formats): neighbours of an Inf convert identically to their solo conversions - fp8run-FMT.md#103
0104 | FMT | DONE | no lane flushes subnormal inputs wrongly and none slows materially (torch-gpu 0.571 vs 0.571 ms per 2^26; Triton 0.568 vs 0.574; torch-cpu +8% in spread) - fp8run-FMT.md#104
0105 | FMT | DONE | largest cross-lane in-table disagreement = 0 steps; all disagreement is category-level at the boundary (finite vs NaN / finite vs Inf) - fp8run-FMT.md#105
0106 | FMT | DONE | sign-asymmetric cases: 0 in torch-gpu, torch-cpu, Triton over the full sweep, both formats - fp8run-FMT.md#106
0107 | FMT | DONE | Exhaustive over every adjacent pair: when the lower neighbour is a subnormal, halfway ties alternate down/up strictly by mantissa parity and always… — fp8run-FMT.md#107
0108 | FMT | DONE | boundary share e4m3fn 0.097 / e5m2 0.100 = uniform expectation; no boundary clustering - fp8run-FMT.md A1 #108
0109 | FMT | DONE | extra bottom code: small-value error improves slightly (zero-collapse 11.6439% -> 11.5768% on Glimmer), large-value error worsens by exactly 0 - fp8run-FMT.md#109
0110 | FMT | DONE | no ranking flip at any tail weight; e4m3fn wins the pure exponential too (0.02651 vs 0.05272) - fp8run-FMT.md A1 #110
0111 | SCALE | ANSWERED | settled by FP8 Hammer F4 (fp8-hammer/f4-scale-modes-results.md): per-tensor = per-row = block-32 = block-128 GEMM error, identical to 3 decimals; plus wave-4 #4 (wave4-4-results.md) activation error scale-scope-independent
0112 | SCALE | DONE | activation block curve monotone, no knee in 16-128: full tensor 0.02119/0.02284/0.02393/0.02462, pool 0.01603/0.01879/0.02106/0.02274 - fp8run-SCALE.md L3 #112
0113 | SCALE | DONE | tile scales (64x104) vs row scales at equal count (1024): 0.026442 vs 0.026456 - a tie - fp8run-SCALE.md#113
0114 | SCALE | DONE | block-size curve on GLG: 16:0.02226 32:0.02394 64:0.02503 128:0.02569 256:0.02607 tensor:0.02642; no sharp knee, defensible knee 128-256 - fp8run-SCALE.md#114
0115 | SCALE | DONE | static vs dynamic ratio 1.025x mean, but worst chunk 0.05645 vs 0.02782 - static's cost is in the tail (simulation) - fp8run-SCALE.md L3 #115
0116 | SCALE | DONE | delayed-scaling gap closes monotonically with window: W1 0.05045, W4 0.03394, W16 0.02816, W64 0.02658 vs dynamic 0.02602 (simulation) - fp8run-SCALE.md L3 #116
0117 | SCALE | DONE | margin x2 minimises total error and zeroes overflow (13 -> 0 values); no trade in scanned range - scale invariance makes margin free (simulation) - fp8run-SCALE.md L3 #117
0118 | SCALE | DONE | bf16-stored scales add +0.0000088 rel RMS over fp32 scales (GLG block-32) - effectively free - fp8run-SCALE.md#118
0119 | SCALE | DONE | e5m2 wins by default: e4m3 cannot store weight block scales at all (scales 1.2e-5..1.3e-4 vs e4m3 floor 0.00195 -> all zero, error 1.0); e5m2 stores them at 0.0519 vs fp32 0.0239 - fp8run-SCALE.md#119
0120 | SCALE | DONE | power-of-two scales add +0.0407 (0.0239 -> 0.0646, GLG block-32) - the costliest scale simplification measured - fp8run-SCALE.md#120
0121 | SCALE | DONE | pow2 scales: no real speed gain in torch lane (interleaved re-bench washes out; first-pass 11.5% was clock drift) and ~5x error cost (0.0927 vs 0.0188) - does not offset - fp8run-SCALE.md L3 #121
0122 | SCALE | DONE | e5m2 scale underflow trigger: block amax < 0.00342; measured 0 of 212,992 GLG block scales underflow (min scale 1.23e-5, within 1.7x of the threshold) - fp8run-SCALE.md#122
0123 | SCALE | DONE | e4m3 scale saturation trigger amax 200,704 (e4m3 data); measured 0 - no real tensor within 3 orders of magnitude - fp8run-SCALE.md#123
0124 | SCALE | DONE | zero-scale block: guarded lanes output exact zeros; raw unguarded division makes the block's 32 codes NaN (0/0); no lane emits stale data - fp8run-SCALE.md#124
0125 | SCALE | DONE | amax=0 tensor: raw scale 0 -> whole tensor NaN; guarded lanes substitute scale 1.0 -> exact zeros - fp8run-SCALE.md#125
0126 | SCALE | DONE | NaN poison scope: per-block numpy = its block only; per-block torch amax on this ROCm build silently drops the NaN (0 NaN scales); per-tensor = whole tensor in both lanes - fp8run-SCALE.md#126
0127 | SCALE | DONE | Inf amax block: surviving nonzero count 0 - scale Inf crushes finite values to 0, the Inf element becomes NaN; block lost entirely - fp8run-SCALE.md#127
0128 | SCALE | DONE | injected outlier (10x/100x block median) changes non-outlier rel RMS by ratio 0.999/0.997 - no measurable degradation under rel RMS (top values' relative error is scale-invariant) - fp8run-SCALE.md#128
0129 | SCALE | DONE | per-block scaling stops protecting at outlier/median ratio ~5x (protects at 2x: 0.02426 vs 0.02640; even at 5x; identical from 10x to 500x) - fp8run-SCALE.md#129
0130 | SCALE | DONE | best clip percentile = 100 (no clipping) on GLG: error rises monotonically to 0.1916 at p90 - smooth tails make clipping pure loss - fp8run-SCALE.md#130
0131 | SCALE | DONE | smoothing toward stale amax creates spikes, not reduces them: worst chunk 0.23550 at alpha 0 -> 0.02782 at alpha 1 = dynamic (simulation) - fp8run-SCALE.md L3 #131
0132 | SCALE | DONE | cadence pairs (simulation): per-token err 0.02602 / 200 updates; per-microbatch 0.04348 / 25; per-step 0.03425 / 4 - microbatch/step order is sequence-dependent - fp8run-SCALE.md L3 #132
0133 | SCALE | DONE | stale weight scale never binds under 0.1%/step drift: stale-fresh gap ~1e-5 at 2000 steps, far under the 0.0265 baseline (simulation) - fp8run-SCALE.md L3 #133
0134 | SCALE | DONE | dynamic per-block scaling pass = 12.2% of total kernel time in the torch lane (0.330 ms pass vs 2.368 ms GEMM, 2048x4096 block-128); other lanes expose no separate pass - fp8run-SCALE.md L3 #134
0135 | SCALE | DONE | scale traffic share: block-32 fp32 scales 11.1% of operand traffic, block-128 3.0%; 1-byte scales 3.0% / 0.78% - fp8run-SCALE.md#135
0136 | SCALE | DONE | Glimmer scale storage (fp32): per-tensor 5,744 B; per-row 28.0 MB; block-128 0.93 GB; block-32 3.72 GB; block-16 7.44 GB - fp8run-SCALE.md#136
0137 | SCALE | DONE | Qwen4 KV cache (41 layers x 2 KV heads x 256): scale overhead per 1M tokens - per-tensor 328 B, per-channel 84 KB, per-token 328 MB, block-32 5.25 GB - fp8run-SCALE.md#137
0138 | SCALE | DONE | one scale shared across 5 sampled Glimmer q_proj layers adds ~0 error (measured -0.00003..-0.00005, inside noise) - fp8run-SCALE.md#138
0139 | SCALE | DONE | shared scale across 256 experts: worst expert (148) added +0.00103 rel RMS (+4.0%); smallest-amax expert gained - fp8run-SCALE.md#139
0140 | SCALE | DONE | sharing one K/V scale adds ~zero error on both models (Glimmer K 0.026474 -> 0.026441; Qwen4 cache K 0.026543 -> 0.026407; V unchanged) - scale invariance - fp8run-SCALE.md L3 #140
0141 | SCALE | DONE | shared Q/K/V scale degrades none measurably (largest increase K +0.0000002); Q's amax governs - fp8run-SCALE.md L3 #141
0142 | SCALE | DONE | two-level vs per-block alone at block-128: difference 0.0000000 - the tensor level is absorbed exactly by the block scales - fp8run-SCALE.md#142
0143 | SCALE | DONE | two-level with pow2 second level: +0.0261 vs free second level (0.051840 vs 0.025694) - the pow2 penalty again - fp8run-SCALE.md#143
0144 | SCALE | DONE | MX split (GLG block-32): shared exponent contributes +0.040692, more than the free-scaled format's whole error (0.023940); unscaled elements 0.092003 - fp8run-SCALE.md#144
0145 | SCALE | DONE | premise inverted: MX penalty ratio falls with block size (QWG 2.99x at 32 -> 1.66x at 256; EMB 4.13x -> 2.78x); MX fails a 2x criterion at small blocks, not large - fp8run-SCALE.md#145
0146 | SCALE | DONE | e8m0 shared scale vs fp32 scale (GLQ block-32): +0.043356 (0.067252 vs 0.023895) - fp8run-SCALE.md#146
0147 | SCALE | DONE | straddling blocks cost +6.9% on the quantise pass and 2.67x scale values (3 segments per 256-tile vs 1 aligned) - fp8run-SCALE.md L3 #147
0148 | SCALE | DONE | partial block gets its own amax scale in reference + torch harness (inheriting costs +2.5% rel. error); _scaled_mm takes no block scales in this stack - fp8run-SCALE.md L3 #148
0149 | SCALE | DONE | combined GEMM error 0.037744 = root-sum-of-squares of the parts (0.026671, 0.026828 -> RSS 0.037823): less than the sum, more than the max - fp8run-SCALE.md#149
0150 | SCALE | DONE | input-channel (per-column) scaling beats output-channel on both tensors (GLQ 0.026364 vs 0.026456; GLG 0.026365 vs 0.026452) - fp8run-SCALE.md#150
0151 | SCALE | DONE | token axis ties channel axis: per-token 0.026169 (256 scales) vs per-channel 0.026093 (6656 scales) - same error for 1/26th the scales - fp8run-SCALE.md L3 #151
0152 | SCALE | DONE | granularity need identical prefill vs decode on both models (block-16 nearly everywhere; only 2 Qwen4 classes differ, both coarser in decode) - fp8run-SCALE.md session 4 (cap2)
0153 | SCALE | DONE | frozen window-0 scale breaches 1.25x bound from decode window 1 (Qwen4 50/91 cache groups, Glimmer 37/104); mechanism is distribution misfit, not amax drift (cache amax growth median 1.000) - fp8run-SCALE.md session 4 (cap2)
0154 | SCALE | DONE | calibration mismatch is one-directional: narrow->wide 0.02660 -> 0.10562 (clipping); wide->narrow +0.3% (oversized scale nearly free) - fp8run-SCALE.md L3 #154
0155 | SCALE | DONE | amax static scale never settles within 1% by 1,048,576 samples (stuck at 82.2% of full amax); p999 scale settles at 262,144 samples - fp8run-SCALE.md L3 #155
0156 | SCALE | DONE | meanabs scale vs amax on GLG: 0.026542 with 6 overflows vs 0.026424 with 0 - nearly free on a smooth tensor - fp8run-SCALE.md#156
0157 | SCALE | DONE | RMS scale vs amax on GLG: 0.028353 with 452 overflows vs 0.026424 with 0 - fp8run-SCALE.md#157
0158 | SCALE | DONE | best headroom factor 1.0 (exact landing); h=0.5 ties exactly (pure binade shift); headroom never helps on GLG - fp8run-SCALE.md#158
0159 | SCALE | DONE | top-binade share after per-tensor scaling ~1e-7 (amax elements only); wasted binades above p99: GLQ 2.11, GLG 1.81, QWG 3.00 - fp8run-SCALE.md#159
0160 | SCALE | DONE | subnormal share of scaled values: per-tensor 0.0275%, per-row 0.0118%, block-128 0.0083%, block-32 0.0068% - finer helps ~4x but scaling itself empties the range - fp8run-SCALE.md#160
0161 | SCALE | DONE | safer direction = larger scale: +5% costs 0.026292 vs exact 0.023940; -5% costs 0.032086 (clipping) - asymmetry 3.5x - fp8run-SCALE.md#161
0162 | SCALE | DONE | rounding scales up (bf16 grid) prevents all 90,735 nearest-rounding overflows at +0.18% error (0.023993 vs 0.023949) - fp8run-SCALE.md#162
0163 | SCALE | DONE | rounding scales down adds 94,780 overflows (185,515 vs 90,735) for +0.0000015 error - strictly bad - fp8run-SCALE.md#163
0164 | SCALE | DONE | bf16-applied scale vs fp32-applied: +0.0000088 rel RMS - indistinguishable - fp8run-SCALE.md#164
0165 | SCALE | DONE | 1% scale error sensitivity: activations (+0.000585 in GEMM probe) > weights (-0.000021, noise) - both small - fp8run-SCALE.md#165
0166 | SCALE | DONE | 10% scale error, smooth vs outlier-heavy tensors: added error ~0 for both (-0.0000119 / +0.0000130) - the expected gap does not appear at tensor level - fp8run-SCALE.md#166
0167 | SCALE | DONE | torch _scaled_mm folds scale_a*scale_b into a float32 output (matches dequantised matmul to 2.6e-8, no output scale, no range loss); hipBLASLt FP8-out needs a caller-supplied D scale chosen in advance - fp8run-SCALE.md#167
0168 | SCALE | DONE | no rescaling ever needed at fp32 accumulation: sequential 52-block sum matches fp64 to 8 sig figs (0.033390167 vs 0.033390166); promote interval irrelevant - fp8run-SCALE.md session 5 (lab4a)
0169 | SCALE | DONE | vanishing floor = block contribution ~4.1e-07 of the running sum (fp32 ulp at magnitude); per-block scales rescue blocks down to accumulator resolution and no further - fp8run-SCALE.md session 5 (lab4a)
0170 | SCALE | DONE | dequant scale mismatch: +0.1% adds 2.6e-05, +1% adds 0.0021, +5% adds 0.0316 (0.0239->0.0555); bf16-stored scales safe (+6.0e-05), e5m2-stored destructive (+0.1146) - fp8run-SCALE.md session 5 (lab4a)
0171 | SCALE | DONE | npy/torch-pt/safetensors/JSON scale round trips all bit-exact (max change 0.0); only deliberate bf16 (0.33% rel) / fp16 (0.19%) grid storage changes scales - fp8run-SCALE.md session 5 (lab4a)
0172 | SCALE | DONE | zero-seeded amax history -> guard scale 1.0: first-step err 0.3573 vs dynamic 0.01148 (31x), one step only - fp8run-SCALE.md session 5 (lab5)
0173 | SCALE | DONE | delayed scaling after a distribution shift: no spike at the shift (0.02651 vs dyn 0.02474), formal recovery 1 step, but mean err +34% vs dynamic for the whole 100-step post-shift window - fp8run-SCALE.md session 5 (lab5)
0174 | SCALE | DONE | one NaN in the amax history poisons every delayed scale for its full window residence: 16 steps (max rule) / 17 (mean rule), no self-healing - fp8run-SCALE.md session 5 (lab5)
0175 | SCALE | DONE | one Inf in the amax history: same full-window persistence as NaN (16/17 steps); scale pinned at infinity-equivalent, tensor effectively zeroed - fp8run-SCALE.md session 5 (lab5)
0176 | SCALE | DONE | activation scales must update every step: cadence 2 mean err 0.14418 vs dynamic 0.01588 (9x), worst chunk ~0.97 at any cadence >=2; plateau 0.18-0.22 from cadence 4 (mixed-tensor stream, harsh regime) - fp8run-SCALE.md session 5 (lab5)
0177 | SCALE | DONE | weight scales never need refreshing under drift: frozen scale (cadence 200) costs +0.09% at 0.1%/step drift, +0.20% at 1%/step over 200 steps; cadence flat 1..200 - opposite regime from activation scales - fp8run-SCALE.md session 5 (lab5b)
0178 | SCALE | DONE | frozen KV scales: cache_k worst +10.8% over 8 windows, but cache_v window 2 blows up 0.21045 vs fresh 0.02286 (9.2x) - episodic clipping, not gradual decay - fp8run-SCALE.md session 5 (lab5b)
0179 | SCALE | DONE | embedding and q_proj want the same granularity: block-32 best for both (EMB 0.02145, GLQ 0.02390); lookup pattern does not make row scales win - fp8run-SCALE.md session 5 (lab4a)
0180 | SCALE | DONE | lm_head granularity = every other role: block-32 0.02354 < block-128 0.02535 < row 0.02640 ~ tensor 0.02642; vocab dimension creates no special need - fp8run-SCALE.md session 5 (lab4a)
0181 | SCALE | DONE | per-token vs per-row-on-transpose is a tie (0.026169 vs 0.026093), both beat per-tensor 0.026421 - fp8run-SCALE.md session 5 (lab4a)
0182 | SCALE | DONE | TN GEMM: fine activation scales benefit 0.00508 vs fine weight scales 0.00211 (2.4x); both-fine 0.03041 vs both-tensor 0.03797 - fp8run-SCALE.md session 5 (lab4a)
0183 | SCALE | DONE | 93.2% of the fine-activation-scale benefit survives per-tensor weights (disappeared share 6.8%) - operand granularity benefits near-independent - fp8run-SCALE.md session 5 (lab4a)
0184 | SCALE | DONE | 85.0% of the fine-weight-scale benefit survives per-tensor activations (disappeared share 15.0%) - fp8run-SCALE.md session 5 (lab4a)
0185 | SCALE | DONE | equal scale budget: best split 75% weights / 25% activations (0.03209); all-on-weights is the worst endpoint (0.03586), all-on-activations 0.03344 - fp8run-SCALE.md session 5 (lab4a)
0186 | SCALE | DONE | toy attention, equal budget: spend on V (block-32 0.020372); K quantisation catastrophic at both granularities (tensor 2.7524, block-32 2.8378) - softmax exponentiates K error - fp8run-SCALE.md session 5 (lab4b)
0187 | SCALE | DONE | reduction-axis (K-block) scales beat output-axis (per-row) on both operands: W 0.03586 vs 0.03729, A 0.03289 vs 0.03740 - fp8run-SCALE.md session 5 (lab4a)
0188 | SCALE | DONE | sparse top-10% activations, nonzero-only error: block-32 0.002595 vs per-tensor 0.026162 (10.1x) - strongest granularity gap in the SCALE family - fp8run-SCALE.md session 5 (lab4b)
0189 | SCALE | DONE | constant tensors quantise bit-exact (rel err 0.0 at 1.0/0.037/0.0031/1e-06, tensor and block-32); zero tensor error undefined (0/0) - fp8run-SCALE.md session 5 (lab4a)
0190 | SCALE | DONE | own block scale rescues an all-subnormal block completely: 1877/1877 values land in normal range, err 0.0629 (tensor scale) -> 0.0249 - fp8run-SCALE.md session 5 (lab4a)
0191 | SCALE | DONE | smoothing scales across neighbouring blocks is a large loss: GLG 0.0239->0.0862, QWG 0.0238->0.1204 - adjacent blocks are not interchangeable - fp8run-SCALE.md session 5 (lab4a)
0192 | SCALE | DONE | clipping values before scaling == clipping the scale, exactly, at p99.0 (0.060133) and p99.9 (0.033863): same percentile scale by construction - fp8run-SCALE.md session 5 (lab4a)
0193 | SCALE | DONE | scale must be chosen post-activation: pre-gate scale on SwiGLU outputs errs 0.264510 vs own-scale 0.026093 (10.1x) - fp8run-SCALE.md session 5 (lab4b)
0194 | SCALE | DONE | residual-addition rescale choice barely matters (all within 1.8%): rms-matched 0.037042 best, fresh amax 0.037489, max-branch 0.037497, branch-1 0.037712 (Qwen4 norm pools, even/odd split) - fp8run-SCALE.md session 5 (lab4b)
0195 | SCALE | DONE | carried residual scale rots linearly: +0.002226/layer, 0.032523 -> 0.117116 over 39 layers vs fresh flat ~0.026 - fp8run-SCALE.md session 5 (lab4b)
0196 | SCALE | DONE | propagating residual scale exceeds 2x fresh error at layer 4 and is over the 0.0265 baseline from the first layer - fp8run-SCALE.md session 5 (lab4b)
0197 | SCALE | DONE | pre-softmax: block-32 0.024240 < tensor 0.026366; post-softmax whole-pool per-tensor: e4m3 0.026353 < e5m2 0.050555 (band-scoped #52 result stands on its own scope) - fp8run-SCALE.md session 5 (lab4b)
0198 | SCALE | DONE | toy attention sensitivity: quantising P errs 0.021468 < quantising V 0.025878 - P is the safer side (reverse of the K/V asymmetry) - fp8run-SCALE.md session 5 (lab4b)
0199 | SCALE | DONE | rotary needs only block-64: output err at 8000 positions 0.016126 vs per-tensor 0.022108, and falls with position; per-frequency scaling buys nothing - fp8run-SCALE.md session 5 (lab4a)
0200 | SCALE | DONE | one scale shared across 8 heads is free: 0.026538 vs per-head 0.026494; worst head (7) 0.026615 under sharing - fp8run-SCALE.md session 5 (lab4a)
0201 | SCALE | DONE | shared scale across GQA groups free: K +0.08%, V -0.08% vs per-group; worst group 1 in both - fp8run-SCALE.md session 5 (lab4a)
0202 | SCALE | DONE | router-input quantisation flips few top-8 slots: per-tensor 1.42%, block-32 0.93% (fine cuts flips by a third); measured on the identified dominant hyper-connection stream (best static proxy, top-8 agreement 0.7188 vs chance 0.031 - true input is a dynamic per-token mix, disclosed) - fp8run-SCALE.md session 5 (lab4c)
0203 | SCALE | DONE | FP8 on the REAL layer-24 router logits keeps only 80.9% of top-8 selections: 2.7% logit error (tensor 0.026850, block-32 0.026783 - blocking buys nothing) flips 19.1% of slots via boundary near-ties; keep the router in higher precision - fp8run-SCALE.md session 5 (lab4c)
0204 | SCALE | DONE | foreign/shared expert scale adds median 0.0069, worst expert 164 adds 0.1337; smallest-amax expert 186 adds only 0.0021 - thin calibration is not the mechanism - fp8run-SCALE.md session 5 (lab4a)
0205 | SCALE | DONE | dynamic cast overhead never becomes negligible: share of cast+GEMM grows 3.9% (M=1) to 49.0% (M=32768) - the premise inverts, overhead is worst at large batch - fp8run-SCALE.md session 5 (lab6)
0206 | SCALE | DONE | prefill: cast pass rivals GEMM at long context - 5.967 ms vs 12.186 ms at 32768 tokens (49% share), parity just beyond the measured range - fp8run-SCALE.md session 5 (lab6)
0207 | SCALE | DONE | fused scale computation: Triton fused cast 0.2765 ms vs torch separate 0.7079 ms (saves 0.4314 ms, 2.56x, codes bit-identical); hipBLASLt takes scales as inputs, no cast pass exists - fp8run-SCALE.md session 5 (lab6)
0208 | SCALE | DONE | separate amax pass penalty = the full 0.4314 ms of #207 (torch 0.7079 vs Triton fused 0.2765 ms, interleaved rounds, no drift artefact) - fp8run-SCALE.md session 5 (lab6)
0209 | SCALE | DONE | amax NaN behaviour is lane-shaped: Triton ignores NaN (returns clean 4.433373), numpy/torch-cpu/torch-gpu tensor+row all propagate NaN; all lanes propagate Inf - set beside #126, no two reductions share a rule - fp8run-SCALE.md session 5 (lab6)
0210 | SCALE | DONE | sampled amax always biased low: median under-read 53%/77% (GLG/QWG) at 0.1% sampling, still 5.8% at 25% sampling; no sampled rate bounds it - fp8run-SCALE.md session 5 (lab4a)
0211 | SCALE | DONE | prev-token amax median rel err 10.0% Qwen4 / 4.6% Glimmer at lag 1, p95 65%/38%; lag 32 barely worse - fp8run-SCALE.md session 4 (cap2)
0212 | SCALE | DONE | running-max (never-decreasing) scale: error ratio vs dynamic hits 2x by step 6, ends 3.69x, median 1.24 - too conservative almost immediately, worsens forever - fp8run-SCALE.md session 5 (lab5b)
0213 | SCALE | DONE | running-average amax scale collapses on spikes: 49 spike chunks err 0.5793 vs dynamic 0.00618 (94x) - averaging is the wrong aggregation for a max-statistic - fp8run-SCALE.md session 5 (lab5b)
0214 | SCALE | DONE | tensor-parallel shard amax scales disagree up to 1.42x (max/min over 4 shards); global scale = largest shard's - fp8run-SCALE.md session 5 (lab4a)
0215 | SCALE | DONE | shard-scale sync rules: geomean 0.026437 ~ median 0.026460 < max rule 0.026537; whole spread 0.4% - fp8run-SCALE.md session 5 (lab4a)
0216 | SCALE | DONE | best cross-device scale sync rule = geometric mean (median tied within noise), per the #215 rule measurement - fp8run-SCALE.md session 5 (lab4a)
0217 | SCALE | DONE | block-32 best for gradients too, but heavy tails blunt it: t3 0.019441 / laplace 0.022378 vs tensor, while real activations gain 10x (0.002612) - blocking pays where range is local structure, not tail - fp8run-SCALE.md session 5 (lab4b)
0218 | SCALE | DONE | backward reuse of forward scales adds only +1.6% when scales are within 18% (grad err 0.026151 under activation scale vs 0.025747 own) - conditional licence, not blanket - fp8run-SCALE.md session 5 (lab4b)
0219 | SCALE | DONE | gradient scales jumpier than activation scales: log2 std 2.2434 vs 2.0298, max jump 8.289 (x313) vs 5.739 (x53) - fp8run-SCALE.md session 5 (lab4b)
0220 | SCALE | DONE | loss scale x static FP8 scale is a cliff: fine at 2^-8/2^0 (0.02652, clip 0), catastrophic at 2^8 (0.9328, 92.7% clipped) and 2^16 (0.9997); dynamic FP8 scaling immune - fp8run-SCALE.md session 5 (lab4a)
0221 | SCALE | DONE | loss-scale/FP8-scale application order is irrelevant: quantise-then-scale == scale-then-quantise, 0.0265243 both - fp8run-SCALE.md session 5 (lab4a)
0222 | SCALE | DONE | calibrated scales are perfectly portable across cast lanes: numpy/torch-gpu/Triton identical error 0.0264574, 0 code disagreements, brute-force selfcheck 1.0 (Vulkan cast leg not measurable) - fp8run-SCALE.md session 5 (lab6)
0223 | SCALE | DONE | cross-format scale transfer is one-way: e5m2 under e4m3 scale free (0.052700 = own); e4m3 under e5m2 scale catastrophic (0.9416 vs 0.0264) - fp8run-SCALE.md session 5 (lab4a)
0224 | SCALE | DONE | cross-model scale transfer fails toward the larger-amax model: Qwen4 under Glimmer scale 0.13400 vs 0.02657 own (scales differ 8.9x); reverse free - fp8run-SCALE.md session 5 (lab4a)
0225 | SCALE | DONE | Glimmer optimal scales grow 1.91x layer 0->51; the middle-layer scale serves both endpoints at +0.14% / +1.07% - fp8run-SCALE.md session 5 (lab4a)
0226 | SCALE | DONE | 8-bit scale storage does not move the granularity knee (block-16 for fp32 and bf16 scale grids, curves identical to 5 dp); e8m0 grid lifts the whole curve and inverts the preference - fp8run-SCALE.md session 5 (lab4a)
0227 | SCALE | DONE | scale-storage breakeven vs 1-byte data: fp32 scales at block 4, bf16 at block 2, e8m0 at block 1; fp32 per-element scales cost 4x the data - fp8run-SCALE.md session 5 (lab4a)
0228 | SCALE | DONE | shared scale-table lookup adds 0.00508 ms over direct use on 53,248 scales (0.01672 vs 0.01164 ms) - 44% premium on a negligible base - fp8run-SCALE.md session 5 (lab6)
0229 | SCALE | DONE | strided scale layout slowdown 1.0002x - none (4.8693 vs 4.8682 ms, interleaved wash) - fp8run-SCALE.md session 5 (lab6)
0230 | SCALE | DONE | per-tensor broadcast scales: no lane waste measured - broadcast 0.3752 ms vs materialised 0.3772 ms tie; materialisation would waste 16,380 B on the test tensor - fp8run-SCALE.md session 5 (lab6)
0231 | SCALE | DONE | scale application order is a tie to 7 sig figs: pre-scale operands 0.0036096240 vs post-scale partials 0.0036096233 (fp32 sim) - fp8run-SCALE.md session 5 (lab6)
0232 | SCALE | DONE | static-vs-dynamic crossover ~M 2000-4000: 16M-element calibration amax costs 0.3819 ms once; dynamic cast per call 0.0362 ms (M=1) to 5.9672 ms (M=32768) - size sets the per-call price, reuse decides - fp8run-SCALE.md session 5 (lab6)
0233 | SCALE | DONE | absolute epsilon on amax is a cliff: eps <=1e-30 harmless (0.026424), eps 1e-20/1e-12 destroys near-zero tensors (err 1.0); relative eps safe at all tested fractions - fp8run-SCALE.md session 5 (lab4a)
0234 | SCALE | DONE | text->code scale shift: median amax ratio 1.000 over 165 classes; worst actor cache_s_l4 11.1x error under foreign scale - fp8run-SCALE.md session 4 (cap2)
0235 | SCALE | DONE | batch scale on single-token decode: median cost 1.01x, p95 7.0x Qwen4, worst cache_s_l1 23.5x (resolution collapse, clip 2e-05) - fp8run-SCALE.md session 4 (cap2)
0236 | SCALE | DONE | foreign-prompt scale worst case 13.1x (cache_s_l13, code->mixed); median ~1.01x all pairs; worst classes all Qwen4 state caches - fp8run-SCALE.md session 4 (cap2)
0237 | SCALE | DONE | load-time scale validation: finite&positive test + amax-recompute test together catch 6/6 corruption classes (nan/zero/negative/x100/x0.01) except a swapped plausible scale, which defeats both - fp8run-SCALE.md session 5 (lab4a)
0238 | SCALE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
0239 | SCALE | DONE | median-token scale: smallest token fine (0.026549 ~ own 0.026272), largest token ruined (0.288389 vs own 0.020316, 14x, all clipping; batch amax span 5.90-20.43) - fp8run-SCALE.md session 5 (lab4a)
0240 | SCALE | DONE | sign-split scales are a wash on real weights: GLG +0.08%, EMB -0.19% vs symmetric; measured skew ~1.0 leaves nothing for split scales to exploit - fp8run-SCALE.md session 5 (lab4a)
0241 | ACCUM | DONE | bf16 accumulation is >2x fp32 at EVERY K (K=64: 9.48e-3 vs 1.49e-7, 63000x gap) - no crossover exists in range - fp8run-ACCUM.md session 5 (lab1)
0242 | ACCUM | DONE | fp16 accumulation within relRMS 0.01 bound up to K=4096 (9.35e-3); first fails at 16384 (1.63e-2) - fp8run-ACCUM.md session 5 (lab1)
0243 | ACCUM | DONE | FAIL: fp8 accumulation unusable beyond trivial K - e4m3 acc errs 0.124 at K=64, e5m2 0.247, both ~0.9-1.0 by K=65536 vs 0.10 ceiling - fp8run-ACCUM.md session 5 (lab1)
0244 | ACCUM | DONE | no model effect: Qwen4 expert (K=2048) bf16 0.0471/fp16 0.0062 vs Glimmer dense (K=6656) bf16 0.0832/fp16 0.0117 - ratio matches sqrt-K; gap is dot length, not model - fp8run-ACCUM.md session 5 (lab1/1b/1c)
0245 | ACCUM | DONE | pairwise tree accumulation drifts 11.0x less than serial in bf16 (relRMS 0.00642 vs 0.0767) - largest in-accumulator error lever - fp8run-ACCUM.md session 5 (lab2)
0246 | ACCUM | DONE | reversing accumulation order changes 100% of bf16 dots; order-difference relRMS 0.117 exceeds the serial error vs truth (0.0767) - a bf16 dot result is an order sample - fp8run-ACCUM.md session 5 (lab2)
0247 | ACCUM | DONE | sorting products ascending by magnitude cuts bf16 dot error 57.9% at K=4096 (0.0767 -> 0.0323) - fp8run-ACCUM.md session 5 (lab2)
0248 | ACCUM | DONE | interleaving large/small products beats large-first grouping (relRMS 0.0635 vs 0.1078) - large-first absorbs the small products against a huge running sum - fp8run-ACCUM.md session 5 (lab2)
0249 | ACCUM | DONE | accuracy improves monotonically as serial chains shorten (serial 0.0767 -> blocked-1024 0.0363 -> blocked-256 0.0195 -> blocked-64 0.0138 -> tree 0.00642); emulation times are numpy artefacts, not hardware evidence - fp8run-ACCUM.md session 5 (lab2)
0250 | ACCUM | DONE | split-K at S=128: merge in fp32 errs 2.48e-7 vs merge in bf16 0.01201 - the merge precision is the whole result; bf16 merge worsens with more splits - fp8run-ACCUM.md session 5 (lab2)
0251 | ACCUM | DONE | YES: split-K with fp8 merge destroys splitting - S=64 e4m3 merge errs 0.1635 vs unsplit serial fp32 1.26e-6 (130000x worse) - fp8run-ACCUM.md session 5 (lab2)
0252 | ACCUM | DONE | optimal split-K: S=64 with fp32 partials merged in fp32 (1.94e-7); with fp8 in the merge the optimum is S=1 (do not split) - the count is a property of the merge format - fp8run-ACCUM.md session 5 (lab2)
0253 | ACCUM | DONE | two alternating accumulators beat one: error ratio 0.632 (0.0485 vs 0.0767) - fp8run-ACCUM.md session 5 (lab2)
0254 | ACCUM | DONE | sign-split accumulation makes near-cancellation 11x WORSE (rel err 315.9 vs 28.1): serial accumulation through cancelling streams is self-correcting (partials stay near zero on the fine grid); splitting forces both sides onto the coarse grid - fp8run-ACCUM.md session 5 (lab2)
0255 | ACCUM | DONE | exponent-band grouping cuts bf16 error 48% (0.0396 vs 0.0767) - sorting's benefit in a hardware-plausible grouped form - fp8run-ACCUM.md session 5 (lab2)
0256 | ACCUM | DONE | single SR run is WORSE than RNE (0.2318 vs 0.1626 at K=16384); only the mean of 16 SR runs beats RNE (0.0579) - SR trades bias for larger variance - fp8run-ACCUM.md session 5 (lab3)
0257 | ACCUM | DONE | SR at storage conversion retains NO benefit: worse than RNE storage (0.0477 vs 0.0324); SR everywhere worse again (0.1074) - one-shot roundings want RNE - fp8run-ACCUM.md session 5 (lab3)
0258 | ACCUM | DONE | SR nondeterminism is 25.3% of dot magnitude run-to-run (std) - not last-bit jitter; bitwise reproducibility is impossible with SR in a bf16 accumulator - fp8run-ACCUM.md session 5 (lab3)
0259 | ACCUM | DONE | truncation at conversion biases outputs to 93.3% of true magnitude (systematic -6.7%), one-directional and non-averaging - fp8run-ACCUM.md session 5 (lab3)
0260 | ACCUM | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
0261 | ACCUM | DONE | truncation on either conversion side costs 1.7-2.0x RNE error, both sides 2.9x (0.0324 -> 0.0943); weight-vs-activation ranking unresolvable on this symmetric probe, disclosed - fp8run-ACCUM.md session 5 (lab3)
0262 | ACCUM | DONE | output conversion to e4m3 is 37.8% of total error variance with fp32 accumulation (0.0324 -> 0.0410) - second only to input storage - fp8run-ACCUM.md session 5 (lab3)
0263 | ACCUM | DONE | error growth is sqrt-K at every precision (fitted exponents f32 0.486, bf16 0.463, f16 0.483) - random walk, precision changes the constant never the exponent - fp8run-ACCUM.md session 5 (lab1)
0264 | ACCUM | DONE | K explains 76.8% of log-error variance vs 20.7% for dynamic range; wide-range inputs err LESS at fixed K (dominant products outgrow the rounding steps) - fp8run-ACCUM.md session 5 (lab1)
0265 | ACCUM | DONE | e5m2 accumulator: ZERO ceiling clip events in all regimes incl. forced drift - it fails by absorption (ulp outgrows increments, sum stalls; final errors 0.56-0.996) long before reaching 57344 - fp8run-ACCUM.md session 5 (lab1/1b/1c)
0266 | ACCUM | DONE | fp32 accumulation never saturates or loses precision at realistic K: relRMS 7.9e-7 (K=2048) to 1.2e-5 (K=262144 stress), worst single dot 2.6e-4 - fp8run-ACCUM.md session 5 (lab1)
0267 | ACCUM | DONE | hipBLASLt FP8 vs torch.matmul bf16-lane outputs differ 0.00290 relRMS, but the difference equals the bf16 arm's own operand-rounding error (0.002899) while hipBLASLt sits at 3.5e-7 - no separable reduction-order component - fp8run-ACCUM.md session 5 (lane)
0268 | ACCUM | DONE | torch scaled_mm and direct hipBLASLt do NOT agree bitwise at FP32 out on identical e4m3 inputs/scales; the difference is accumulation order only — WHY-PHASE-LOG.md session 2 (#268 leg)
0269 | ACCUM | DONE | no Triton-vs-vendor accumulation gap: Triton fp32-acc err 3.4886e-7 vs hipBLASLt 3.4916e-7 (ratio 0.9991) - fp8run-ACCUM.md session 5 (lane2)
0270 | ACCUM | DONE | yes — on the Vulkan LUT lane the FP8 accumulator absorbs and pins (err vs exact 0.283 @K=64, 2.456 @K=256, 11.05 @K=1024, 46.43 @K=4096, exact sum 47.43; FP32-acc err 0.0000 on the same lane): inferred accumulation is per-step FP8 re-encode, far below the ROCm lanes FP32 accumulation — BATTERY-LOG.md session 2 (C1 ACCUM sweep, RADV 9070 XT)
0271 | ACCUM | DONE | softmax denominators need fp32: denominator precision alone sets attention output error - f32 2.3e-7, bf16 0.0438, e4m3 1.55 (destroyed) - fp8run-ACCUM.md session 5 (lab4)
0272 | ACCUM | DONE | fp8 accumulation corrupts attention scores more than the value sum (0.3128 vs 0.2199) - softmax exponentiation amplifies score error - fp8run-ACCUM.md session 5 (lab4)
0273 | ACCUM | DONE | fp8-accumulated microbatch gradients drift 0.4038 relRMS with +0.3057 systematic signed bias after 512 microbatches - biased, not just noisy - fp8run-ACCUM.md session 5 (lab3)
0274 | ACCUM | DONE | training probe: fp8-stored gradients + fp32 accumulation = fp32 loss exactly (0.007946); fp8 accumulation outright = 0.221977 (28x worse) - store narrow, accumulate wide - fp8run-ACCUM.md session 5 (lab3)
0275 | ACCUM | DONE | microbatch order moves final loss by 1.49% relative spread across 8 shuffles (fp8 storage/fp32 acc arm) - fp8run-ACCUM.md session 5 (lab3)
0276 | ACCUM | DONE | per-block rescaling inside fp32 accumulation adds no error of its own (block scales 0.04065 vs global scale 0.04267) - fp8run-ACCUM.md session 5 (lab2)
0277 | ACCUM | DONE | aligning block scales to powers of two HURTS: error 0.04065 -> 0.08790 (2.2x) - snapped scales misfit every block by up to 41% - fp8run-ACCUM.md session 5 (lab2)
0278 | ACCUM | DONE | Kahan compensation in bf16: 37.0x error reduction (0.0928 -> 0.00251) at 3.8x emulation time (~4 ops/add) - fp8run-ACCUM.md session 5 (lab3)
0279 | ACCUM | DONE | Neumaier two-term compensation retains 100.9% of Kahan's benefit (0.00165 vs 0.00251) - the two-term form is the whole benefit - fp8run-ACCUM.md session 5 (lab3)
0280 | ACCUM | DONE | PARTIAL: only the high-cancellation bin populated (construction artefact, disclosed) - there compensation is worth 21x (12.84 -> 0.605); the by-bin split itself was not measured - fp8run-ACCUM.md session 5 (lab3)
0281 | ACCUM | DONE | subnormal-range accumulation in e4m3 returns noise: relRMS 1.0, signed bias +0.03125, vs fp32 1.1e-6 on the same tiny products - no precision, not degraded precision - fp8run-ACCUM.md session 5 (lab3)
0282 | ACCUM | DONE | order-dependence floor is per-precision, not universal: spread as fraction of dot magnitude bf16 5.69%, fp16 0.71%, fp32 8.5e-7 - ordering moves you inside the spread; only precision shrinks it - fp8run-ACCUM.md session 5 (lab2)
0283 | ACCUM | DONE | best blocked size 64 (0.0138); full tree beats all blocked variants (0.00642) - blocked is the best serial-compatible scheme, not the best scheme - fp8run-ACCUM.md session 5 (lab2)
0284 | ACCUM | DONE | periodic fp32 merge beats pure bf16 monotonically: interval 64 -> 0.00956, 256 -> 0.0188, 1024 -> 0.0362, never -> 0.0767 - fp8run-ACCUM.md session 5 (lab2)
0285 | ACCUM | DONE | fp32 checkpointing does NOT prevent long-K blowup: at K=65536 no tested interval (256/1024/4096) holds the 0.01 bound (0.0181/0.0353/0.0852 vs pure bf16 0.3148) - constant factor, not regime change - fp8run-ACCUM.md session 5 (lab2)
0286 | ACCUM | DONE | accumulation error is democratic: largest 10 of 4096 fp32 rounding events carry 1.18% of total step error - no heavy tail to fix - fp8run-ACCUM.md session 5 (lab1)
0287 | ACCUM | DONE | orientation does not change accumulation error: TN 3.4916e-7 vs NT 3.4885e-7 (tie); NN/TT unreachable through torch's FP8 lane (row-major x col-major only) - fp8run-ACCUM.md session 5 (lane)
0288 | ACCUM | DONE | the fast TN orientation gives up nothing: NT nominally lowest by 0.09% = a tie - speed and accuracy do not pull apart - fp8run-ACCUM.md session 5 (lane)
0289 | ACCUM | DONE | storage error 0.0372474 vs accumulation-only 1.06e-6: fp32 accumulation neither hides nor adds - the fp8 GEMM error budget is entirely storage - fp8run-ACCUM.md session 5 (lab1)
0290 | ACCUM | DONE | fp64 accumulation changes 128/128 outputs vs fp32, 112/128 beyond one ulp, max rel diff 8.6e-5 - real but 400x below storage error; a determinism tool, not accuracy - fp8run-ACCUM.md session 5 (lab1)
0291 | ACCUM | DONE | zeros accumulate exactly: bf16 acc error at K=4096 falls with density 1.0->0.0958, 0.5->0.0436, 0.1->0.0201, 0.01->0.00558 - error counts nonzero products, not K - fp8run-ACCUM.md session 5 (lab1)
0292 | ACCUM | DONE | MoE segment-sparse dots sit on the dense error curve at matched effective K (4096->0.0666, 1024->0.0350, 256->0.0232) - sparsity is just shorter dots - fp8run-ACCUM.md session 5 (lab1)
0293 | ACCUM | DONE | cross-layer compounding is gentler than K growth: 12 layers 0.0145 -> 0.0512 with decaying ratio (tanh contraction) vs a flat 1.36x per K-doubling in one GEMM - fp8run-ACCUM.md session 5 (lab4)
0294 | ACCUM | DONE | per-layer requantisation does NOT reset error: end error 0.1190 with rescaling vs 0.0512 carrying fp32 activations - it adds a fresh storage error per layer - fp8run-ACCUM.md session 5 (lab4)
0295 | ACCUM | DONE | residual stream must stay wide: end-of-stack error 0.0512 fp32 residual vs 0.1207 e4m3 residual - fp8run-ACCUM.md session 5 (lab4)
0296 | ACCUM | DONE | reverse split confirms #272: QK-fp32/PV-fp8 (0.2199) beats QK-fp8/PV-fp32 (0.3128) - the fp32 budget belongs on the score dot - fp8run-ACCUM.md session 5 (lab4)
0297 | ACCUM | DONE | under one dominating score (gap 12): fp32 loses ~0% of small-probability mass, bf16 loses 4.2%, e4m3 loses 100.0% (computed small mass exactly 0.0) - lab4b rerun after lab4's unresolving design - fp8run-ACCUM.md session 5 (lab4/4b)
0298 | ACCUM | DONE | max subtraction is mandatory in low precision: without it 6804/131072 bf16 exp terms overflow to Inf; with it zero overflows (lab4b bf16-exp rerun) - fp8run-ACCUM.md session 5 (lab4/4b)
0299 | ACCUM | DONE | layernorm statistics precision shifts the whole layer coherently: output error f32 3.2e-7, bf16 0.2385, e4m3 5.95 - statistics stay fp32 - fp8run-ACCUM.md session 5 (lab4)
0300 | ACCUM | DONE | one-pass vs two-pass variance in an e4m3 accumulator: 0.9856 vs 0.9854 - a tie at total loss; the formula question only exists once the accumulator works - fp8run-ACCUM.md session 5 (lab4)
0301 | ACCUM | DONE | Welford/two-pass/one-pass variance in fp8: 0.9854316/0.9854325/0.9856132 - dead heat at ~98.5% error, no ranking exists at this accumulator precision - fp8run-ACCUM.md session 5 (lab4)
0302 | ACCUM | DONE | router-dot accumulation precision flips top-8 selections: e4m3 58.2%, bf16 9.2%, fp16 2.3%, fp32 0% - 3x worse than quantising the finished logits (SCALE #203: 19.1%) - fp8run-ACCUM.md session 5 (lab4)
0303 | ACCUM | DONE | fp8 router accumulation flips are symmetric noise, not expert bias: max selection-frequency deviation 0.0078, mean 0.0023 (random-geometry probe; trained-router caveat recorded) - fp8run-ACCUM.md session 5 (lab4)
0304 | ACCUM | DONE | pow2 scale application in fp32 is bit-exact (0.0 error, 1M/1M exact); arbitrary scale rounds every product (2.53e-8, 100% inexact) - lab2b clean rerun after lab2's cast confound - fp8run-ACCUM.md session 5 (lab2/2b)
0305 | ACCUM | DONE | delayed scaling x accumulation precision barely interacts: bf16 err drifts 0.0340 -> 0.0378 over 200 drifting steps, fp32 flat - the staleness cost is small and lands on quantisation - fp8run-ACCUM.md session 5 (lab5)
0306 | ACCUM | DONE | amax tolerates rounding completely: amax over e4m3-rounded values gives scale error 0.0 (self-consistent top code); bf16 amax 0.14% scale error, downstream GEMM error unchanged - fp8run-ACCUM.md session 5 (lab5)
0307 | ACCUM | DONE | amax granularity -> downstream GEMM error: block-32 0.01714 < tensor 0.02254 << p99.9 0.33513 (clipping heavy tails costs 15x) - fp8run-ACCUM.md session 5 (lab5)
0308 | ACCUM | DONE | SR defeats stagnation: RNE moves a bf16 weight by 0.0 for all updates <= 0.5 ulp; SR tracks exact expectation down to 0.01 ulp - SR's one unambiguous win - fp8run-ACCUM.md session 5 (lab3)
0309 | ACCUM | DONE | error feedback recovers 45x of fp8 storage loss (0.0261 -> 0.000580) - strongest compensation measured, because it fixes storage error, the dominant term - fp8run-ACCUM.md session 5 (lab3)
0310 | ACCUM | DONE | no visible drift amplification at 10000 steps: parameter drift 0.144% relRMS with RNE fp8 update storage - per-step rounding behaves as noise, not compounding bias - fp8run-ACCUM.md session 5 (lab3)
0311 | ACCUM | DONE | mixed placement beats uniform bf16, early precision beats late at equal cost: uniform bf16 0.0613, early-fp32 0.0538, late-fp32 0.0584, uniform fp32acc 0.0510 - fp8run-ACCUM.md session 5 (lab4)
0312 | ACCUM | DONE | single-layer downgrade sensitivity: layer 0 (0.0531) > layer 5 (0.0518) > layer 11 (0.0514) vs 0.0510 baseline - graded, no cliff - fp8run-ACCUM.md session 5 (lab4)
0313 | ACCUM | DONE | clipping inputs does NOT lower the required accumulation precision - it raises it: lowest passing (0.01 bound) is fp16 unclipped and at 99.9%, but fp32 at 99% and 95% clips - fp8run-ACCUM.md session 5 (lab4)
0314 | ACCUM | DONE | accumulation errors are independent across outputs of one GEMM (mean signed correlation -0.0008) - correlation lives along depth (#346), not width - fp8run-ACCUM.md session 5 (lab5)
0315 | ACCUM | DONE | separate multiply-then-add costs 7.3% more error than FMA in a bf16 accumulator (0.07022 vs 0.06542) - the second rounding is real but small - fp8run-ACCUM.md session 5 (lab6)
0316 | ACCUM | DONE | tensor path vs fp32 fallback paths diverge only at fp32-rounding level (max 1.75e-4 abs, rel ~1e-6); tensor err 3.49e-7 actually below fp32 GEMM 6.34e-7 - fp8run-ACCUM.md session 5 (lane)
0317 | ACCUM | DONE | Triton BLOCK_K 32/64/128/256 outputs are BIT-IDENTICAL (max pairwise diff 0.0) - WMMA reduction order is fixed by the instruction, not the tiling - fp8run-ACCUM.md session 5 (lane2)
0318 | ACCUM | DONE | single-pass vs staged split-8 reduction tie: 3.4886e-7 vs 3.4834e-7 - fp32 partials make staging free - fp8run-ACCUM.md session 5 (lane2)
0319 | ACCUM | DONE | register vs staged accumulation: 9.78% of outputs differ bitwise, max 1.5e-5 - bitwise-different, numerically irrelevant - fp8run-ACCUM.md session 5 (lane2)
0320 | ACCUM | DONE | atomic split-K is nondeterministic (11.4% of outputs vary across 16 runs) but negligibly: max spread 1.9e-5, relRMS 2.2e-8; deterministic spread exactly 0 - fp8run-ACCUM.md session 5 (lane2)
0321 | ACCUM | DONE | deterministic reduction is 8.2x FASTER than atomic split-K at 1024x4096x1024 (0.369 vs 3.030 ms) - fp32 global atomics are the expensive epilogue on gfx1201; determinism is profitable, not a cost - fp8run-ACCUM.md session 5 (lane2)
0322 | ACCUM | DONE | order-dependence is identical for e5m2 and e4m3 inputs (fwd/rev divergence 0.10248 vs 0.10143) - set by the accumulator mantissa, not input exponent range - fp8run-ACCUM.md session 5 (lab6)
0323 | ACCUM | DONE | bf16 accumulation of e5m2 products is marginally safer than e4m3 products (0.08017 vs 0.08345, -4%) - the shared-exponent effect is real but a curiosity, not a design rule - fp8run-ACCUM.md session 5 (lab6)
0324 | ACCUM | DONE | fp16 accumulation of e5m2 dots first overflows at operand scale 1024 (K=1024; partials cross the 65504 ceiling); fp32 handles it - wide-range inputs need a wide-range accumulator - fp8run-ACCUM.md session 5 (lab6)
0325 | ACCUM | DONE | mixed-format fp8 accumulation: the NARROWER format wins (e4m3 0.6659 vs e5m2 0.8541) - finer grid beats wider range for in-range partials; both catastrophic vs bf16 0.0599 - fp8run-ACCUM.md session 5 (lab6)
0326 | ACCUM | DONE | rounding products once (bf16, fp32 acc) is 37x cheaper than rounding the running sum (bf16 acc): 0.00173 vs 0.0642 - where rounding happens beats its precision - fp8run-ACCUM.md session 5 (lab3)
0327 | ACCUM | DONE | with fp32 accumulation, ~all error is product rounding: exact products 1.21e-6, bf16 products 0.00173, e4m3 products 0.0324 - fp8run-ACCUM.md session 5 (lab3)
0328 | ACCUM | DONE | same-sign products accumulate far worse: bf16 0.5859 vs mixed-sign 0.0697 (8.4x); fp32 2.20e-6 vs 1.32e-6 - one-directional rounding compounds as bias - fp8run-ACCUM.md session 5 (lab1)
0329 | ACCUM | DONE | accumulation error rises monotonically with input correlation (bf16: rho 0->0.0744, 0.5->0.3933, 0.9->0.4959, 0.99->0.5076), saturating at the same-sign limit - fp8run-ACCUM.md session 5 (lab1)
0330 | ACCUM | DONE | integer mantissa accumulation with shared exponent BEATS fp32: 7.51e-8 vs 1.05e-6 (14x) - exact integer block sums, one rounding at the boundary (block-scale quire) - fp8run-ACCUM.md session 5 (lab2)
0331 | ACCUM | DONE | block-floating-point accumulator ranks between: 0.00158 vs fp32 1.05e-6 and fp8 0.613 - 390x better than the fp8 accumulator it would replace - fp8run-ACCUM.md session 5 (lab2)
0332 | ACCUM | DONE | inside-dot block scales at 2^+-40 spread: 0 overflows, 1 subnormal loss in 131072 products - the cost of inside placement is bf16 product rounding (0.00180 vs 4.01e-7), not headroom - fp8run-ACCUM.md session 5 (lab2)
0333 | ACCUM | DONE | output scale before vs after fp32 accumulation differs by 1.48e-6 relRMS - pure rounding noise, no systematic effect - fp8run-ACCUM.md session 5 (lab2)
0334 | ACCUM | DONE | scaling once per block partial beats scaling every product: 1.11e-7 vs 9.51e-7 (8.6x), 0 overflows either way - fp8run-ACCUM.md session 5 (lab2)
0335 | ACCUM | DONE | scales stored in e4m3 cause 60.5% of total error variance (exact scales 0.02159 vs fp8 scales 0.03433) - fp32 accumulation cannot protect quantised scales - fp8run-ACCUM.md session 5 (lab2)
0336 | ACCUM | DONE | accumulate-requantise cycles compound with exponent 0.795 (superlinear, sub-geometric): err 0.0266 at 1 cycle -> 0.5751 at 64; fp8 recurrent state lifetime is tens of cycles - fp8run-ACCUM.md session 5 (lab3)
0337 | ACCUM | DONE | fp8 KV cache error does not drift with context: per-tensor cache output error 1.477/1.454/1.312 at 256/1024/4096 tokens - flat, set by storage granularity from the first token - fp8run-ACCUM.md session 5 (lab4)
0338 | ACCUM | DONE | recency bias is real (late tokens keep 2.4-6x more true weight than early: bf16 survival 0.184/0.072/0.440 by quarter) but absorption dwarfs it: 88-94% of terms contribute nothing; two artefact designs caught and disclosed en route - fp8run-ACCUM.md session 5 (lab4/4b/4c)
0339 | ACCUM | DONE | incremental vs fresh fp8 attention divergence is large from the first checkpoint and flat (1.519 at 64, 1.272 at 256, 1.276 at 1024) - a different computation from the start, not a drift - fp8run-ACCUM.md session 5 (lab4)
0340 | ACCUM | DONE | simple input statistics predict accumulation error poorly: log-linear model R2 = 0.279 over 300 dots - error depends on the realised rounding path, not summaries - fp8run-ACCUM.md session 5 (lab5)
0341 | ACCUM | DONE | the max-partial/mean-product flag cannot identify high-error dots: precision 0.04 / recall 0.10 at 25% flag rate, 0.0/0.0 at 10% - clean negative for this statistic - fp8run-ACCUM.md session 5 (lab5)
0342 | ACCUM | DONE | selective fp32 redo with the #341 flag recovers nothing beyond the redone share (10% redone: 0.3811 vs 0.3815; 50%: 0.1037) - the strategy is only as good as its flag - fp8run-ACCUM.md session 5 (lab5)
0343 | ACCUM | DONE | per-row adaptive precision is weak: top-quartile rows in fp32 (25% cost) improves error only 0.0871 -> 0.0738 vs uniform fp32 1.36e-6 - row magnitude is a poor selector - fp8run-ACCUM.md session 5 (lab5)
0344 | ACCUM | DONE | per-token MoE adaptive precision by routing confidence: low-margin quartile in fp32 improves 0.02615 -> 0.02266 (-13%) - real but marginal - fp8run-ACCUM.md session 5 (lab5)
0345 | ACCUM | DONE | absolute error concentrates mildly in large outputs (top decile holds 16.0%); relative error concentrates in small outputs (0.4695 vs 0.0381 top decile) - fp8run-ACCUM.md session 5 (lab5)
0346 | ACCUM | DONE | fp8 errors correlate across layers (mean signed correlation 0.515; 51.5% of pairs |corr|>0.5) - they march as a systematic shift, not cancel as noise - fp8run-ACCUM.md session 5 (lab4)
0347 | ACCUM | DONE | a fitted per-layer correction bias does NOT transfer: test error 0.0530 without vs 0.0546 with - the correlated error is input-dependent structure, not a constant offset - fp8run-ACCUM.md session 5 (lab4)
0348 | ACCUM | DONE | fp8 storage + fp32 accumulation dominates bf16-everything: err 0.0436 at 1 B/elem vs 0.1038 at 2 B/elem; per byte 0.0436 vs 0.0519 - fp8run-ACCUM.md session 5 (lab5)
0349 | ACCUM | DONE | bf16 accumulation has no speed case: 0.301 ms vs fp32-acc 0.272 ms at 1024x4096x1024 (emulated per-block rounding; native bf16-acc tl.dot rejected by the backend) - WMMA rate is input-bound - fp8run-ACCUM.md session 5 (lane2)
0350 | ACCUM | DONE | fp8 accumulation loses on both axes at real shapes: 73-78% SLOWER than fp32-acc and error 0.150 vs 3.9e-7 at 512x2048x4096 and 32x2048x4096 - no rational fp8-acc trade on this card - fp8run-ACCUM.md session 5 (lane2)
0351 | EDGE | DONE | No flush anywhere: a dot of pure e4m3fn subnormal inputs sums to exactly the fp64 value (3.994141) in both the torch _scaled_mm lane and the Triton... - fp8run-EDGE.md#351
0352 | EDGE | DONE | Denormal-range products are preserved too: 512 products of 2^-3 x 2^-5 (= 2^-8, below e4m3fn's min normal) accumulate to exactly 2.0 in both lanes. - fp8run-EDGE.md#352
0353 | EDGE | DONE | The smallest nonzero product a GEMM can return is the square of the min subnormal, exactly: 3.81e-6 (e4m3fn) and 2.33e-10 (e5m2), with fp32 output. - fp8run-EDGE.md#353
0354 | EDGE | DONE | Vulkan LUT convert == Layer 0 definition on all 25,515 probes incl. denormals/boundary; only divergences are the explained -0.0 sign code and the >464 GPU-NaN boundary - BATTERY-LOG.md session 3 (s3_c1.json)
0355 | EDGE | DONE | One NaN in A poisons exactly its output row — 64 of 4096 outputs, no spread, no containment — in both formats and both lanes (torch _scaled_mm and ... - fp8run-EDGE.md#355
0356 | EDGE | DONE | One NaN in B poisons exactly its output column — 64 of 4096 outputs — in both formats and both lanes. - fp8run-EDGE.md#356
0357 | EDGE | DONE | One NaN in a softmax row makes all 16 outputs NaN, with and without max-subtraction; zero finite probabilities survive. - fp8run-EDGE.md#357
0358 | EDGE | DONE | One NaN in a LayerNorm row makes the mean and variance NaN and all 16 outputs NaN. - fp8run-EDGE.md#358
0359 | EDGE | DONE | Overflow ladder by format: e4m3fn saturates (448 from scale 440 up, never Inf), e4m3std goes to Inf from scale 400, e5m2 keeps representing growth ... - fp8run-EDGE.md#359
0360 | EDGE | DONE | First scale reaching max code / first scale giving Inf: e4m3fn 432.0 / never (under saturating reference semantics it pins at 448; the torch lane i... - fp8run-EDGE.md#360
0361 | EDGE | DONE | Inf x 0 inside a dot poisons the whole output row to NaN in both lanes. - fp8run-EDGE.md#361
0362 | EDGE | DONE | +Inf and -Inf in the same dot produce NaN across the row in both lanes - fp8run-EDGE.md#362
0363 | EDGE | DONE | No wraparound anywhere: over-range casts never wrap to small values in any lane. - fp8run-EDGE.md#363
0364 | EDGE | DONE | Cancellation gives +0, and an all-(-0) product row also gives +0 in the WMMA lane — IEEE's 'sum of like-signed zeros keeps the sign' rule does not ... - fp8run-EDGE.md#364
0365 | EDGE | DONE | A -0 operand row and a +0 operand row produce identical outputs (+0) — the sign of zero does not survive a GEMM on this lane, so it cannot propagat... - fp8run-EDGE.md#365
0366 | EDGE | DONE | A -0.0 scale produces all-zero outputs with signbit share 0.0 — the outputs are +0; the negative zero's sign is silently dropped by the _scaled_mm ... - fp8run-EDGE.md#366
0367 | EDGE | DONE | An all-zero row of A produces exactly zero outputs (max abs 0.0). - fp8run-EDGE.md#367
0368 | EDGE | DONE | An all-zero column of B produces exactly zero outputs (max abs 0.0). - fp8run-EDGE.md#368
0369 | EDGE | DONE | With both operands zero, the fused-bias Triton GEMM returns the bias bitwise at every output (max deviation 0.0). - fp8run-EDGE.md#369
0370 | EDGE | DONE | K=0 is accepted by torch _scaled_mm and returns an all-zero matrix of the requested shape - fp8run-EDGE.md#370
0371 | EDGE | DONE | torch _scaled_mm REJECTS K=1 ('trailing dimension of mat1 must be divisible by 16'); the Triton lane runs it and is exact: fp32-out max error 0.0 v... - fp8run-EDGE.md#371
0372 | EDGE | DONE | At and above the top of the e4m3fn range everything pins to 448 under saturating semantics (inputs 448 through 492.8 all -> 448); under torch seman... - fp8run-EDGE.md#372
0373 | EDGE | DONE | e5m2's top boundary: inputs up to 60928 round/saturate to 57344; the first input past the top midpoint (61931.5 > 61440) becomes Inf. - fp8run-EDGE.md#373
0374 | EDGE | DONE | The min normal survives a 64-term GEMM exactly in both formats (e4m3fn: 64 x 2^-6 = 1.0 exact; e5m2: 64 x 2^-14 exact). - fp8run-EDGE.md#374
0375 | EDGE | DONE | Stage trace of the smallest denormal: storage preserves it; a x0.5 scale kills it to 0; a x2 scale promotes it to the next code; an fp32 sum of 100... - fp8run-EDGE.md#375
0376 | EDGE | DONE | Every lane rounds halfway cases ties-to-even, with zero deviations: torch-gpu, torch-cpu and Triton agree with the RNE table on all 126 e4m3fn and ... - fp8run-EDGE.md#376
0377 | EDGE | DONE | Accumulator rounding and storage rounding are the same rounding: sums landing exactly on e4m3 midpoints, stored via a GEMM's fp8 output, match dire... - fp8run-EDGE.md#377
0378 | EDGE | DONE | The e4m3fn pattern census is lane-identical: NaN codes are exactly {0x7F, 0xFF}, there are no Inf codes, on both the GPU and CPU torch lanes. - fp8run-EDGE.md#378
0379 | EDGE | DONE | All six e5m2 NaN payloads (and both e4m3fn NaN codes) read as NaN at cast time, and in a GEMM each poisons exactly its output row (16/16 outputs), ... - fp8run-EDGE.md#379
0380 | EDGE | DONE | The e5m2-Inf -> e4m3fn conversion splits by lane in one hop: torch goes Inf -> NaN code (0x7F/0xFF); Triton goes Inf -> 57344 (saturated e5m2) -> 448. - fp8run-EDGE.md#380
0381 | EDGE | DONE | Saturation hides failure one layer longer than Inf: with a 70000-valued input, e5m2 fails visibly at layer 1 (Inf), while e4m3fn silently pins laye... - fp8run-EDGE.md#381
0382 | EDGE | DONE | Input flushing and product flushing are the same policy on this hardware — neither happens: both ROCm lanes preserve denormal inputs (#351) and den... - fp8run-EDGE.md#382
0383 | EDGE | DONE | On real Glimmer matrices (layer-12 gate/down, 85% of quantised codes subnormal at unit scale), flushing products is total (relRMS 1.0 — every produ... - fp8run-EDGE.md#383
0384 | EDGE | DONE | Reduction order is unrevealable with identical values at K=8192: serial, pairwise-tree, blocked-64 and blocked-256 fp32 simulations all agree bit-e... - fp8run-EDGE.md#384
0385 | EDGE | DONE | Serial fp32 absorption is total below half-ulp: adding 2^-25 to 1.0 changes nothing in 2,000,000 serial additions (never), while pairwise accumulat... - fp8run-EDGE.md#385
0386 | EDGE | DONE | A saturated e5m2 output moves only past the half-step: at exactly +4096 (half the top step) it stays 57344 (ties-to-even); at +4098 it overflows to... - fp8run-EDGE.md#386
0387 | EDGE | DONE | Both formats are exactly sign-symmetric: zero asymmetric finite magnitudes in either table (exhaustive). - fp8run-EDGE.md#387
0388 | EDGE | DONE | Zero times large is order-dependent only through Inf: product-then-scale gives exactly 0 in both formats; scale-first turns the large partner into ... - fp8run-EDGE.md#388
0389 | EDGE | DONE | A zero scale does not sterilise a NaN: with scale_a = 0, the NaN-containing row still produces 16 NaNs; all other rows are exactly 0. - fp8run-EDGE.md#389
0390 | EDGE | DONE | Multiplying by a 1.0 scale changes nothing: 0 of 200,003 sweep values change code, and the fp32 dequantised values are bit-identical. - fp8run-EDGE.md#390
0391 | EDGE | DONE | All-zero block threshold: a real 1024-value Glimmer-distribution block (amax 3.49) quantises to all zeros below scale 2.80e-4 (e4m3fn) / 2.19e-6 (e... - fp8run-EDGE.md#391
0392 | EDGE | DONE | All-saturated block threshold: the same block saturates entirely only above scale 1.59e5 (e4m3fn, pinning at 448) / 2.10e7 (e5m2, escaping to Inf). - fp8run-EDGE.md#392
0393 | EDGE | DONE | Quantisation is run-to-run stable: identical codes over 100 repeated runs, and the result cannot flip — block assignment and RNE rounding are pure ... - fp8run-EDGE.md#393
0394 | EDGE | DONE | Power-of-two boundary values round identically in torch-gpu and torch-cpu (0 code diffs in 150 values per format); Triton differs on 35 e4m3fn valu... - fp8run-EDGE.md#394
0395 | EDGE | DONE | Scale round-trips settle instead of drifting: repeated apply-scale/quantise/remove-scale cycles reach a fixed code in 4–39 steps for s in {1.5, 2, ... - fp8run-EDGE.md#395
0396 | EDGE | DONE | A NaN scale poisons at the granularity's full footprint: per-tensor -> all 16384 outputs, block-32 -> 2048 outputs (64 blocks of 32 on the test ten... - fp8run-EDGE.md#396
0397 | EDGE | DONE | An Inf scale maps finite dots to +-Inf and zero dots to NaN: reference leg gives [448(sat), -448, 448, 448] for e4m3fn storage and [Inf, -Inf, 5734... - fp8run-EDGE.md#397
0398 | EDGE | DONE | A denormal fp32 scale (1e-42) is honoured, not flushed: all 4096 GEMM outputs are nonzero and match the fp64 reference to 5.3e-4 max relative devia... - fp8run-EDGE.md#398
0399 | EDGE | DONE | Softmax over a row containing +Inf is not one-hot under either convention: with max-subtraction every output is NaN (Inf - Inf at the peak poisons ... - fp8run-EDGE.md#399
0400 | EDGE | DONE | The uniform per-token probability 1/K survives fp8 storage only while 1/K stays above the subnormal floor: e4m3fn stores it exactly at K=8 and 128,... - fp8run-EDGE.md#400
0401 | EDGE | DONE | With max-subtraction the fp32 softmax sums to exactly 1.0; stored back, the exp values die at gap 6.93 (e4m3fn) / 11.79 (e5m2) below the max — a to... - fp8run-EDGE.md#401
0402 | EDGE | DONE | A constant LayerNorm row outputs all zeros for any eps > 0 (1e-5 and 1e-12 agree) and all NaN at eps = 0 (0/0). - fp8run-EDGE.md#402
0403 | EDGE | DONE | A single huge outlier in a LayerNorm row does not zero the rest at fp8 storage: of 1024 positions, ~1008–1023 stay nonzero for outlier magnitudes 1... - fp8run-EDGE.md#403
0404 | EDGE | DONE | Smallest over-max pair: (min subnormal, max) sums just past max in both formats (448.00195 / 57344.0000153); the smallest pair whose sum actually c... - fp8run-EDGE.md#404
0405 | EDGE | DONE | The absorption ratio (largest addend that leaves X unchanged, relative to X) is set by the local half-step: e4m3fn 3.3% at X=1.875, 3.6% at 448, 6.... - fp8run-EDGE.md#405
0406 | EDGE | DONE | GELU at the extremes is tame: at the max code it returns the value itself (448 / 57344), at the most negative code -0.0, NaN inputs give NaN output... - fp8run-EDGE.md#406
0407 | EDGE | DONE | Sigmoid saturates to exactly 1 from x = 3.44 (e4m3fn-stored output) / 2.71 (e5m2) and to exactly 0 below x = -6.93 / -11.79 — the same subnormal-fl... - fp8run-EDGE.md#407
0408 | EDGE | DONE | The attention exp gaps: exp overflows at gap ln(top midpoint) = 6.14 (e4m3fn) / 11.03 (e5m2), and exp(-gap) stores zero beyond gap 6.93 / 11.78 (ha... - fp8run-EDGE.md#408
0409 | EDGE | DONE | One extreme key poisons attention at every tested amplification: with fp8-stored scores, multiplying one key by f = 2 already changes 124–125 of 12... - fp8run-EDGE.md#409
0410 | EDGE | DONE | Mask-fill leakage is format-split: filling masked positions with -1e9 or -65504 leaks exactly 0 in e5m2 (the fill casts to -Inf and exp(-Inf) = 0) ... - fp8run-EDGE.md#410
0411 | EDGE | DONE | The mask substitute matters by regime: in the mid regime (scores ~-30) an e4m3fn substitute leaks 1.4e-183 — negligible; in the deep regime (scores... - fp8run-EDGE.md#411
0412 | EDGE | DONE | Real router logits contain no exact ties: across 256 tokens x 256 experts of captured layer-24 Qwen4 logits, zero rows have an exact tie inside the... - fp8run-EDGE.md#412
0413 | EDGE | DONE | Quantising the same real logits to e4m3fn changes 546 of 2048 top-8 slots (2.13 per token; 222 of 256 tokens affected), shifting expert load by up ... - fp8run-EDGE.md#413
0414 | EDGE | DONE | Dirichlet-style stored distributions bleed mass with K: e4m3fn's deficit hits 1.0 (total loss) from K=32000 up; e5m2's deficit grows 0.009 (K=32000... - fp8run-EDGE.md#414
0415 | EDGE | DONE | Inverse-CDF sampling over an fp8-stored distribution never picks a zero-probability token: 0 picks in 1,000,000 draws (12 zero-prob tokens in the p... - fp8run-EDGE.md#415
0416 | EDGE | DONE | Sampling temperature stored in fp8 rounds to zero at T <= 9.77e-4 (e4m3fn) / 7.63e-6 (e5m2) — half the min subnormal. - fp8run-EDGE.md#416
0417 | EDGE | DONE | A loss stored in fp8 reads exactly zero below 9.77e-4 (e4m3fn) / 7.63e-6 (e5m2); with a 2^10 loss scale the floors drop to 9.54e-7 / 7.45e-9. - fp8run-EDGE.md#417
0418 | EDGE | DONE | The subnormal staircases: e4m3fn has 7 subnormal codes plus the min-normal step (8 treads counted by the leg), e5m2 has 3 plus 1 (4 treads). - fp8run-EDGE.md#418
0419 | EDGE | DONE | Sub-step updates die under RNE and survive proportionally under stochastic rounding: at u/step = 0.01–0.5, RNE survival is 0 in every case (the upd... - fp8run-EDGE.md#419
0420 | EDGE | DONE | FP8 Adam state is broken at both ends: for |g| <= 0.1 the second-moment state v collapses to 0 (its increments (1-b2) g^2 underflow the grid; bound... - fp8run-EDGE.md#420
0421 | EDGE | DONE | A momentum impulse never dies exactly — in any format, including fp32: requantised decay by 0.9 parks the contribution at the smallest subnormal co... - fp8run-EDGE.md#421
0422 | EDGE | DONE | A raw scale-1.0 cast of the full Glimmer checkpoint saturates NOTHING (0 of 29,776,626,688 values above the e4m3fn top midpoint; checkpoint amax ma... - fp8run-EDGE.md#422
0423 | EDGE | DONE | Tensor-type ranking: saturation rate is 0.0 for every type (embed/head, norm, ffn, attn, other) in both formats — the ranking is degenerate at the ... - fp8run-EDGE.md#423
0424 | EDGE | DONE | Positional-encoding values quantise with position-independent error (max abs err 0.0312 e4m3fn / 0.0624 e5m2 at positions 1000 and 100000 alike — t... - fp8run-EDGE.md#424
0425 | EDGE | DONE | Rotary-pair norm deviation after fp8 storage: 4.0% (e4m3fn) / 7.5% (e5m2) RMS relative deviation of the (cos, sin) pair norm from 1 across 8192 pos... - fp8run-EDGE.md#425
0426 | EDGE | DONE | A row computed alone (M=1) and as row 0 of an M=64 GEMM is bitwise identical (max diff 0.0). - fp8run-EDGE.md#426
0427 | EDGE | DONE | K=1 GEMM: rejected by torch _scaled_mm (dimension must be divisible by 16); run through the Triton lane the single product is exact in fp32 out (ma... - fp8run-EDGE.md#427
0428 | EDGE | DONE | Zero-padding K is free and exact (padded route bitwise identical to the exact-K GEMM, same fp64 error); garbage-padding K is catastrophic (NaN code... - fp8run-EDGE.md#428
0429 | EDGE | DONE | Partial-tile rows cost nothing measurable: M=1000 vs M=1024 give identical per-row errors (mean 1.31e-9 both; edge band rows 992–999 identical at 3... - fp8run-EDGE.md#429
0430 | EDGE | DONE | Transpose-twice is lossless in both forms: the torch view round-trip and a materialised double transpose each change 0 of 12,288 codes. - fp8run-EDGE.md#430
0431 | EDGE | DONE | A row slice of a finished GEMM equals a GEMM of the slice, bitwise (max diff 0.0). - fp8run-EDGE.md#431
0432 | EDGE | DONE | Concatenated-K (two K=512 GEMMs summed in fp32) differs from one K=1024 GEMM by at most 7.6e-6 absolute, and is slightly closer to fp64 (rel err 3.... - fp8run-EDGE.md#432
0433 | EDGE | DONE | Folding a broadcast scale in before storage vs applying it after costs almost nothing at these factors: early relRMS 0.02655 vs late 0.02643 (a +0.... - fp8run-EDGE.md#433
0434 | EDGE | DONE | Identical-subnormal dots stall by accumulator, not by lane: fp32 serial reaches the exact 195.3125; the GPU fp32-accumulated GEMM is exact at every... - fp8run-EDGE.md#434
0435 | EDGE | DONE | Order leaves residue at saturation: the [+max, +max, -max, -max] stream summed with per-step fp8 requantisation ends at -448 (e4m3fn — the second +... - fp8run-EDGE.md#435
0436 | EDGE | DONE | An fp16 accumulator overflows where fp32 is exact: 2048 products of 24.0 x 24.0 (e4m3 code 0x5C) sum to exactly 1,179,648 in both fp32-accumulated ... - fp8run-EDGE.md#436
0437 | EDGE | DONE | The e4m3fn identity sweep is clean: all 256 codes pass through a x1.0 GEMM with zero mishandled values in both the _scaled_mm and Triton lanes - fp8run-EDGE.md#437
0438 | EDGE | DONE | The e5m2 identity sweep is clean: all 256 codes, zero mishandled in both lanes - fp8run-EDGE.md#438
0439 | EDGE | DONE | Random bit patterns never hang either lane, in either format - fp8run-EDGE.md#439
0440 | EDGE | DONE | Quantised feedback loops fall into three regimes: at rho = 0.9 both formats collapse to the all-zero fixed point; at rho = 1.0 both park in a limit... - fp8run-EDGE.md#440
0441 | LAYOUT | DONE | Yes — NN has real FP8 kernels in hipBLASLt on gfx1201: 16 candidates, pick 0.2488 ms at 2048x2048x4096 vs TN's pick 0.2101 ms (NN/TN = 1.18x), and ... - fp8run-LAYOUT.md#441
0442 | LAYOUT | DONE | NT also has a full candidate set (16) in every shape tested, but its pick is the worst-calibrated: at 2048x2048x4096 NT's pick is the slowest of th... - fp8run-LAYOUT.md#442
0443 | LAYOUT | DONE | TT has kernels everywhere (16 candidates) and is shape-sensitive: competitive at 2048x2048x4096 (pick 0.2209 ms, second fastest) but the slowest by... - fp8run-LAYOUT.md#443
0444 | LAYOUT | DONE | DONE-NEGATIVE: rocBLAS exposes no FP8 GEMM on this install at all — there is no rocblas FP8 entry point to sweep (rocBLAS headers absent, ROCm 7.2.... - fp8run-LAYOUT.md#444
0445 | LAYOUT | DONE | torch _scaled_mm runs exactly one layout natively: A row-major + B column-major (the TN canonical form) - fp8run-LAYOUT.md#445
0446 | LAYOUT | DONE | Triton cares a lot, and its ranking inverts hipBLASLt's: at 1024^3 with a fixed 64x64x32 tile, NT (B in col-major storage) is fastest (0.0644 ms), ... - fp8run-LAYOUT.md#446
0447 | LAYOUT | DONE | scalar-lane orientation ranking INVERTS the library lane: TT fastest (1055 ms) < NN 1171 ~ NT 1172 < TN 1183 at 1024^3; 2048^3 cells walled by the ~2 s single-dispatch cap (device lost, recorded as the result) - BATTERY-LOG.md session 3 (s3_c1.json)
0448 | LAYOUT | DONE | RowWise scales are read correctly — no hidden transpose, no axis mix-up: with scale_a (M,1) and scale_b (1,N) both supplied, the output matches the... - fp8run-LAYOUT.md#448
0449 | LAYOUT | DONE | No wrong-axis application in the measured lane: the column-wise B scale lands on output columns (the #448 separation test — correct-axis reference ... - fp8run-LAYOUT.md#449
0450 | LAYOUT | DONE | Swapping per-tensor for per-row/per-column scales changes the route, not the logged descriptor: the HIPBLASLT_LOG API trace is line-for-line identi... - fp8run-LAYOUT.md#450
0451 | LAYOUT | DONE | Scale dtype is an eligibility gate, not a pick knob: bf16 scales are rejected in both modes ('Invalid scaling configuration' — TensorWise wants fp3... - fp8run-LAYOUT.md#451
0452 | LAYOUT | DONE | Exact LD is not beaten by padding: TN e4m3 at 1024^3, padA sweep 0/1/8/16/24/32 gives pick times 0.0385/0.0405/0.0394/0.0392/0.0397/0.0388 ms — fla... - fp8run-LAYOUT.md#452
0453 | LAYOUT | DONE | LD+1 hurts exactly one place: B-side in hipBLASLt — pick 0.0483 ms vs 0.0386 at exact LD (+25%), and the pick degrades (pick/best 1.87 vs ~1.3) - fp8run-LAYOUT.md#453
0454 | LAYOUT | DONE | No fallback cliff at LD offsets 8/16/24: e4m3 pick times stay in 0.0388–0.0397 ms across the whole pad sweep on both sides; the pick stays in the s... - fp8run-LAYOUT.md#454
0455 | LAYOUT | DONE | FP8 is hurt more than BF16, and only at LD+1 on B: BF16's padB sweep is flat (0.0369–0.0383 ms, +1% at +1) where FP8 pays +25% at the same offset; ... - fp8run-LAYOUT.md#455
0456 | LAYOUT | DONE | Padded zeros are never read as data: the torch lane cannot run K=4095 at all (K must be divisible by 16), and its zero-padded route reproduces the ... - fp8run-LAYOUT.md#456
0457 | LAYOUT | DONE | A base address offset by 1 byte changes nothing in the torch lane: offsets 0,1,2,4,8,16 bytes all accepted, all exact (relerr 0 vs the aligned refe... - fp8run-LAYOUT.md#457
0458 | LAYOUT | DONE | No vectorisation cliff across alignment steps: A at byte offsets 0/16/32/64/256 times 0.642/0.646/0.652/0.642/0.639 ms at 2048x4096x2048 — flat. - fp8run-LAYOUT.md#458
0459 | LAYOUT | DONE | 256-byte alignment unlocks nothing over 64-byte: same sweep as #458 — the 256B point (0.639 ms) is the fastest by 0.5%, inside noise, with the same... - fp8run-LAYOUT.md#459
0460 | LAYOUT | DONE | Output alignment is the one that costs: misaligning only C by 4 bytes in the Triton lane costs +21% (0.0821 vs 0.0680 ms), while misaligning A or B... - fp8run-LAYOUT.md#460
0461 | LAYOUT | DONE | Scale-buffer alignment is a non-issue: a scale tensor offset by 4 bytes is accepted and runs at 0.188 ms vs 0.183 ms aligned (+3%, inside run-to-ru... - fp8run-LAYOUT.md#461
0462 | LAYOUT | DONE | The question is not expressible in either lane: fp8bench's batched mode offers exactly two batch-stride regimes (full = operand size, or 0 = broadc... - fp8run-LAYOUT.md#462
0463 | LAYOUT | DONE | Zero-stride B broadcast does avoid the traffic, and at 256^3 x8 in the Triton lane it nearly halves the time (0.0185 vs 0.0357 ms full-stride), wit... - fp8run-LAYOUT.md#463
0464 | LAYOUT | DONE | The broadcast sides are NOT symmetric: zero-stride B saves 48% (0.0185 vs 0.0357 ms) while zero-stride A saves nothing (0.0358 ms), both exact. - fp8run-LAYOUT.md#464
0465 | LAYOUT | DONE | Overlapping strides produce exactly what the strides describe, silently: with A's batch stride halved, batch 1's output matches the overlapped-memo... - fp8run-LAYOUT.md#465
0466 | LAYOUT | DONE | A row-sliced A shows no slice-specific hidden copy: the profiler records the same copy events for the sliced and contiguous arms (both dominated by... - fp8run-LAYOUT.md#466
0467 | LAYOUT | DONE | A column-sliced B does trigger a real hidden copy — a float8_copy kernel (45.6 us) appears in the slice's profile where the contiguous arm has none... - fp8run-LAYOUT.md#467
0468 | LAYOUT | DONE | A transposed view reaches _scaled_mm as a descriptor, not a copy: the profile of a call on b.t() shows aten::_scaled_mm with no copy kernel attribu... - fp8run-LAYOUT.md#468
0469 | LAYOUT | DONE | Break-even is ~22 GEMM calls at 2048x2048x4096: one fp8 transpose of a 2048x4096 operand costs 0.839 ms through torch (its transpose kernel runs at... - fp8run-LAYOUT.md#469
0470 | LAYOUT | DONE | Routing the transpose through fp32 nearly doubles the break-even: 1.570 ms per conversion vs 0.839 ms direct-fp8, i.e - fp8run-LAYOUT.md#470
0471 | LAYOUT | DONE | Convert-once beats convert-every-step by 2.6x over a 4-GEMM chain (0.266 vs 0.702 ms). - fp8run-LAYOUT.md#471
0472 | LAYOUT | DONE | A swizzled (grouped) launch order helps a Triton FP8 GEMM modestly at 1024^3: naive row-major pid order 0.0752 ms vs grouped 0.0712 ms (−5%) at the... - fp8run-LAYOUT.md#472
0473 | LAYOUT | DONE | Swizzle group size barely matters once grouping is on: GROUP_M 4 and 8 tie at 0.0712 ms, 16 is 0.0721 ms — a shallow optimum across the whole 4–16 ... - fp8run-LAYOUT.md#473
0474 | LAYOUT | DONE | DONE-NEGATIVE: no lane accepts packed sub-byte FP8 - fp8run-LAYOUT.md#474
0475 | LAYOUT | DONE | Interleaving A and B in one allocation changes nothing: 0.0302 ms interleaved vs 0.0299 ms separate at 1024^3. - fp8run-LAYOUT.md#475
0476 | LAYOUT | DONE | Interleaved scales are rejected: a scale tensor strided out of an interleaved buffer (stride 8) fails with 'Invalid scaling configuration' — torch'... - fp8run-LAYOUT.md#476
0477 | LAYOUT | DONE | Output dtype does not change the kernel: at 2048x4096x2048, fp32/bf16/fp16/fp8 outputs time 0.248/0.255/0.252/0.257 ms (within 4%), and the HIPBLAS... - fp8run-LAYOUT.md#477
0478 | LAYOUT | DONE | BF16 out vs FP32 out: 0.255 vs 0.248 ms (+2.7%), same descriptor family, no pick change. - fp8run-LAYOUT.md#478
0479 | LAYOUT | DONE | No lane silently defaults an output scale — because the torch API has no output-scale parameter at all: fp8 output is stored at implicit scale 1.0,... - fp8run-LAYOUT.md#479
0480 | LAYOUT | DONE | Skinny-N (2048x64x2048): TN's pick wins (0.0185 ms), then NN (0.0204), TT (0.0220), NT last (0.0305). - fp8run-LAYOUT.md#480
0481 | LAYOUT | DONE | Tall-M (8192x256x512): TN's pick wins again (0.0252 ms), NN and NT tie mid-pack (0.0332/0.0311), TT last (0.0402, pick/best 1.46). - fp8run-LAYOUT.md#481
0482 | LAYOUT | DONE | The orientation ranking sharpens with K: at 256x256, K=512 all four picks sit within 1.37x (TN 0.0093 best); at K=8192 TN wins outright (0.0241 vs ... - fp8run-LAYOUT.md#482
0483 | LAYOUT | DONE | A's storage order matters in Triton: K-major (row-major) A streams at 31.0 TF vs N-major (col-major) A's 21.1 TF at 1024^3 — a 32% penalty for the ... - fp8run-LAYOUT.md#483
0484 | LAYOUT | DONE | B prefers the opposite order: col-major B streams at 34.7 TF vs row-major B's 31.0 TF (+12%). - fp8run-LAYOUT.md#484
0485 | LAYOUT | DONE | Splitting the output along N slightly wins in the torch lane: two 2048x1024 calls total 0.229 ms vs one 2048x2048 call at 0.245 ms (−7%) at K=4096. - fp8run-LAYOUT.md#485
0486 | LAYOUT | DONE | Splitting along M loses: two half-M calls total 0.347 ms vs 0.245 ms for the single call (+42%). - fp8run-LAYOUT.md#486
0487 | LAYOUT | DONE | In-place FP8 accumulation bleeds: after 50 accumulate rounds into an fp8 buffer, relRMS error is 0.572 vs 0.0 for accumulating in fp32 and casting ... - fp8run-LAYOUT.md#487
0488 | LAYOUT | DONE | In-place vs fresh output is the same kernel: in the Triton lane the difference is purely the epilogue (load-add-store vs store — MODE=1 vs MODE=0 i... - fp8run-LAYOUT.md#488
0489 | LAYOUT | DONE | Beta costs no extra pass in a fused epilogue: beta = 0 / 0.5 / 1 / 2 time 0.0857 / 0.0727 / 0.0688 / 0.0695 ms vs 0.0708 ms for the no-beta kernel ... - fp8run-LAYOUT.md#489
0490 | LAYOUT | DONE | Alpha folds into the input scales for free and exactly: folding alpha=3.7 into scale_a gives bitwise-identical output to applying it after (max dif... - fp8run-LAYOUT.md#490
0491 | LAYOUT | DONE | A fused bias does not change the kernel, it just removes a pass: fused 0.882 ms vs GEMM+bias-pass 0.951 ms at 2048x2048x4096 in the Triton lane (−7%) - fp8run-LAYOUT.md#491
0492 | LAYOUT | DONE | A fused activation likewise: fused GELU 0.901 ms vs GEMM + separate GELU 0.950 ms (−5%), same kernel, epilogue math only. - fp8run-LAYOUT.md#492
0493 | LAYOUT | DONE | Column-major output is not offered: _scaled_mm has no output-layout parameter and always returns row-major, so a col-major consumer pays a transpos... - fp8run-LAYOUT.md#493
0494 | LAYOUT | DONE | Requesting the transposed output via the swapped formulation ties the naive route: swapped GEMM 0.732 ms vs GEMM-then-transpose 0.744 ms, and the t... - fp8run-LAYOUT.md#494
0495 | LAYOUT | DONE | A stride-2 view into a larger buffer is read CORRECTLY by the torch lane (relerr 0.0 vs the packed reference) at +20% time (0.0187 vs 0.0156 ms). - fp8run-LAYOUT.md#495
0496 | LAYOUT | DONE | Tile-blocked storage beats row-major for repeated GEMMs in the Triton lane: blocked T=32/64/128 time 0.0699/0.0704/0.0712 ms vs row-major 0.0784 ms... - fp8run-LAYOUT.md#496
0497 | LAYOUT | DONE | The winning storage block size does not have to match the kernel tile: T=32, 64 and 128 are within 2% of each other against a 64x32 kernel tile, wi... - fp8run-LAYOUT.md#497
0498 | LAYOUT | DONE | For a blocked operand, per-block scales in tile order cost +6.8% over per-row scales in row order (0.4107 vs 0.3844 ms in the scaled Triton kernel)... - fp8run-LAYOUT.md#498
0499 | LAYOUT | DONE | Scale layout decides eligibility before it decides speed - fp8run-LAYOUT.md#499
0500 | LAYOUT | DONE | Padding the scale vector is free: a (M+64,1) scale buffer sliced to (M,1) is accepted and produces results identical to the exact-length scale (sam... - fp8run-LAYOUT.md#500
0501 | LAYOUT | DONE | A transposed-stored operand described as non-transposed produces the transposed product, not garbage: the kernel's output matches the as-described ... - fp8run-LAYOUT.md#501
0502 | LAYOUT | DONE | The swapped formulation (B^T A^T, then transpose the output) is 2.9x slower than the direct call in the torch lane (0.736 vs 0.255 ms at 2048x4096x... - fp8run-LAYOUT.md#502
0503 | LAYOUT | DONE | The kernel prefers the large operand as A in the torch lane: 4096x1024 @ 1024x256 direct (large as A) 0.0353 ms vs the swapped route (large as B, p... - fp8run-LAYOUT.md#503
0504 | LAYOUT | DONE | Output LD does not decide the pick in the Triton lane (there is no pick — one kernel), and its speed is flat: LD = N / N+8 / N+64 / 2N time 0.0713 ... - fp8run-LAYOUT.md#504
0505 | LAYOUT | DONE | A gapped output LD is written correctly: with sentinel-filled gaps (777.0), every gap element survives untouched at every LD in the sweep, and the ... - fp8run-LAYOUT.md#505
0506 | LAYOUT | DONE | With LD aligned, a base offset costs little in Triton: offset 0 / +256B / +1B time 0.0713 / 0.0687 / 0.0773 ms — the +1B case is +8%, the 256B case... - fp8run-LAYOUT.md#506
0507 | LAYOUT | DONE | Later-row alignment (the LD) matters more than the first row's (the base): base offsets cost ≤8% (#506) while an LD violation on the library lane c... - fp8run-LAYOUT.md#507
0508 | LAYOUT | DONE | No 2MB-page penalty is measurable: an operand placed to cross a 2MB boundary times 0.0757 ms vs 0.0801 ms contained — the crossing case is nominall... - fp8run-LAYOUT.md#508
0509 | LAYOUT | DONE | Same-pool vs separate pools: no difference (0.0291 vs 0.0295 ms at 1024^3). - fp8run-LAYOUT.md#509
0510 | LAYOUT | DONE | A Fortran-order array is interpreted by strides, and the FP8 lane refuses it: torch.tensor() on an F-order numpy array preserves F-order strides ([... - fp8run-LAYOUT.md#510
0511 | LAYOUT | DONE | _scaled_mm's layout rule is absolute: of the four row/col-major combinations, exactly one (A row-major, B col-major) runs; the other three error - fp8run-LAYOUT.md#511
0512 | LAYOUT | DONE | rocBLAS accepts no FP8 layouts at all on this install (no FP8 GEMM entry point — #444), so the accept matrix is one-sided: hipBLASLt accepts all fo... - fp8run-LAYOUT.md#512
0513 | LAYOUT | DONE | In-kernel transposed loads lose to plain loads but beat the two-pass route: Triton GEMM with transposed A loads 0.1011 ms vs 0.0694 ms with a pre-t... - fp8run-LAYOUT.md#513
0514 | LAYOUT | DONE | Load width is not directly observable from user code; the measurable proxy — achieved rate by storage order at fixed tile — is A: 31.0 TF (K-major)... - fp8run-LAYOUT.md#514
0515 | LAYOUT | DONE | Neither alignment condition is load-bearing in the Triton lane: base-offset and LD sweeps are flat within +8% worst case (#506), so '128-bit loads ... - fp8run-LAYOUT.md#515
0516 | LAYOUT | DONE | An odd K costs a modest, bounded tail tax in the library lane: K=4095 pick 0.2399 ms vs K=4096 0.2069 ms (+16%), pick quality similar (ratio 1.40 v... - fp8run-LAYOUT.md#516
0517 | LAYOUT | DONE | Odd M/N taxes ~11% without breaking the pick: 2047^3 pick 0.1406 ms vs 2048^3 0.1269 ms, pick/best 1.20 vs 1.32 — the odd shape's pick is if anythi... - fp8run-LAYOUT.md#517
0518 | LAYOUT | DONE | Split-K loses for skinny shapes in the library lane: at 256x256x16384 (NT), chunk counts 1/2/4/8 total 0.0930/0.1073/0.1374/0.2000 ms — monotonical... - fp8run-LAYOUT.md#518
0519 | LAYOUT | DONE | Split-K partials need fp32: fp32 partials are exact at every chunk count (rel_l2 0 in fp8bench; 0.0 in the Triton split), fp16 partials cost rel_l2... - fp8run-LAYOUT.md#519
0520 | LAYOUT | DONE | Grouping several small matrices in one buffer is slightly worse than separate buffers in the torch lane: 8x256^3 grouped 0.0894 ms vs separate 0.08... - fp8run-LAYOUT.md#520
0521 | LAYOUT | DONE | Grouping by shared B vs shared A is a wash: 0.0863 vs 0.0850 ms over 8 GEMMs. - fp8run-LAYOUT.md#521
0522 | LAYOUT | DONE | Reuse across roles costs one conversion, paid once: X as A runs 0.0303 ms; X^T as A with per-call conversion 0.0679 ms; with a resident transpose 0... - fp8run-LAYOUT.md#522
0523 | LAYOUT | DONE | Keeping both orientations resident wins a mixed workload clearly: 20 alternating-orientation calls cost 0.535 ms resident vs 0.923 ms converting on... - fp8run-LAYOUT.md#523
0524 | LAYOUT | DONE | Conversion cost scales with bytes moved, not perimeter: across six shapes, transpose time fits bytes at R^2 = 0.953 and perimeter at R^2 = 0.015. - fp8run-LAYOUT.md#524
0525 | LAYOUT | DONE | Layout conversion is value-lossless by either route: direct fp8 transpose vs fp32-intermediate transpose differ in 0 of 1,048,576 codes. - fp8run-LAYOUT.md#525
0526 | LAYOUT | DONE | Torch's fp8 transpose leaves the card idle: 6 GB/s vs 420 GB/s for a plain copy at 4096x4096 — 1.4% of copy bandwidth. - fp8run-LAYOUT.md#526
0527 | LAYOUT | DONE | Fusing conversion into the producing GEMM's store ties the standalone route in Triton: writing the transposed product directly 0.148 ms vs GEMM + t... - fp8run-LAYOUT.md#527
0528 | LAYOUT | DONE | Fusing conversion into the consuming GEMM's loads does win: in-kernel transposed load chain 0.1011 ms vs standalone transpose + normal GEMM 0.1088 ... - fp8run-LAYOUT.md#528
0529 | LAYOUT | DONE | A row permutation is free and exact: GEMM on permuted A equals the permuted GEMM output bitwise, and permute-then-GEMM times the same as GEMM-then-... - fp8run-LAYOUT.md#529
0530 | LAYOUT | DONE | Caller-side zero-tile skipping does not break even by 90% zero tiles in the row-strip construction: dense 0.0726 ms vs skip-route 0.0870 ms at 90% ... - fp8run-LAYOUT.md#530
0531 | LAYOUT | DONE | The dense kernel does not skip zero tiles: _scaled_mm time at 0% / 50% / 90% zero-tile shares is 0.0299 / 0.0295 / 0.0292 ms — flat (the 2% drift i... - fp8run-LAYOUT.md#531
0532 | LAYOUT | DONE | Tile-blocked intermediate storage loses in a two-GEMM chain: 0.0513 ms vs 0.0423 ms for a row-major intermediate. - fp8run-LAYOUT.md#532
0533 | LAYOUT | DONE | Chaining into a transposed consumer costs +19% with no extra pass: the in-kernel-transpose chain runs 0.0504 ms vs 0.0423 ms for the plain row-majo... - fp8run-LAYOUT.md#533
0534 | LAYOUT | DONE | Per-row scales are the chain-friendly choice: a per-row-scaled fp8 output feeds the next GEMM by folding scales into its loads — no extra pass exis... - fp8run-LAYOUT.md#534
0535 | LAYOUT | DONE | Storing the scale in the same allocation as the data has no measurable effect on the next GEMM (chain time 0.0420 ms, in line with #532's row-major... - fp8run-LAYOUT.md#535
0536 | LAYOUT | DONE | A column-scale layout passed to a kernel expecting row scales is silently wrong by 0.386 relerr — the full spread of the scale ratios — and no lane... - fp8run-LAYOUT.md#536
0537 | LAYOUT | DONE | In-place transposition of a non-square matrix corrupts: a naive sequential in-place flat transpose of a 3x5 matrix leaves 6 of 15 elements wrong — ... - fp8run-LAYOUT.md#537
0538 | LAYOUT | DONE | Aliasing the output over A is accepted everywhere and forgiven only by luck: hipBLASLt's degen path runs aliased descriptors through every stage wi... - fp8run-LAYOUT.md#538
0539 | LAYOUT | DONE | Aliasing over B is the same story with a worse theory: at 256^3 it also survives (relerr 0.0), and at 1024^3 it also returns NaN-poisoned output - fp8run-LAYOUT.md#539
0540 | LAYOUT | DONE | A submatrix view with row and column offsets runs at full speed and exactly: view 0.0300 ms vs extracted contiguous copy 0.0301 ms, relerr 0.0 in t... - fp8run-LAYOUT.md#540
0541 | LAYOUT | DONE | A strided diagonal cannot enter the dense path as a view — it must be materialised into a dense matrix that is 99.6% zeros, and the dense GEMM then... - fp8run-LAYOUT.md#541
0542 | LAYOUT | DONE | Reversing both inputs to col-major does not transpose the result — it errors: the torch lane rejects both-col-major outright (#445 matrix) - fp8run-LAYOUT.md#542
0543 | LAYOUT | DONE | When only one operand can be made contiguous, it does not matter which: A-noncontiguous 0.0297 ms, B-noncontiguous 0.0297 ms, both-contiguous 0.029... - fp8run-LAYOUT.md#543
0544 | LAYOUT | DONE | Break-even for making an operand contiguous: A row-slices are already views (contiguous() is a no-op, ~0.000 ms), so A never needs paying for; B's ... - fp8run-LAYOUT.md#544
0545 | LAYOUT | DONE | Non-contiguous input hurts more than non-contiguous output in the Triton lane: strided input +8.8% (0.0726 vs 0.0667 ms), strided output (2x LD) +2... - fp8run-LAYOUT.md#545
0546 | LAYOUT | DONE | combined == separate buffers (1170.90 vs 1170.78 ms); RADV ACCEPTS a +2-byte-misaligned SSBO offset (alignment=4) and completes, no fault - BATTERY-LOG.md session 3 (s3_c1.json)
0547 | LAYOUT | DONE | push-constant vs descriptor delivery: delta 0.03% at 512^3 (147.03 vs 146.98 ms) - no measurable difference at 20 B params - BATTERY-LOG.md session 3 (s3_c1.json)
0548 | LAYOUT | DONE | Host-visible memory runs through no lane: a pinned host tensor passed to _scaled_mm is rejected ('Expected all tensors to be on the same device') - fp8run-LAYOUT.md#548
0549 | LAYOUT | DONE | DONE-NEGATIVE: managed/unified memory placement is not expressible through any lane available here — torch exposes no managed-allocation tensor rou... - fp8run-LAYOUT.md#549
0550 | LAYOUT | DONE | Address distance between A and B does not matter: with B placed 0 / 1 / 16 / 256 MB after A in one allocation, GEMM time is 0.0298 / 0.0297 / 0.029... - fp8run-LAYOUT.md#550
0551 | STATE | ANSWERED | settled by FP8 Hammer F8 (fp8-hammer/f8-wave5-flavors-results.md): no FP8 batch cliff exists on the tested panel - pick constant to B=200,000
0552 | STATE | DONE | no FP8 batch cliff at any workspace cap (0/32/256 MB); pick constant on 16x1x3 to B=200,000 - fp8run-STATE.md#552
0553 | STATE | DONE | no cliff in the shape family; first pick change at B=3 (128x128x4096), B=10 (512^3, 1024^3), never (16x1x3, 2048x2048x4096) - fp8run-STATE.md#553
0554 | STATE | DONE | batched pick churns through 6 picks at B=1..89 then settles; per-GEMM curve has a hump (1.87 us at B=34, 5.45 us at B=100) - fp8run-STATE.md#554
0555 | STATE | DONE | batched beats singles from B=1 (no crossover); 512^3 batched B=10 already 3.73 us/GEMM vs 15.29 single - fp8run-STATE.md#555
0556 | STATE | QUEUED | run path: loop-grouped FP8 calls; the absence of a grouped/mixed-shape call is the finding (wall-as-result for the native half)
0557 | STATE | QUEUED | run path: loop-grouped FP8 calls; the absence of a grouped/mixed-shape call is the finding (wall-as-result for the native half)
0558 | STATE | DONE | pick is workspace-flat: identical pick+time at caps 0..256 MB on all panel shapes; winning candidates all declare 0 workspace - fp8run-STATE.md#558
0559 | STATE | DONE | FP8 and BF16 both reach their fastest pick at 0 bytes workspace on both panel shapes - fp8run-STATE.md#559
0560 | STATE | ANSWERED | settled by FP8 Hammer F8 (workspace flips 0/64 in FP8) against wave-2 #37's BF16/FP32 flip family (wave2-verification.md): the FP8 flip family is empty on the tested panel
0561 | STATE | DONE | zero workspace: no fallback, no error, same pick and speed in the raw lane; torch/Triton lanes have no user workspace to zero - fp8run-STATE.md#561
0562 | STATE | DONE | reported workspace is 0; caps of 1/2/10 MB change neither pick nor speed - fp8run-STATE.md#562
0563 | STATE | DONE | shared workspace buffer 0.207 ms/call vs hipMalloc-per-call 3.241 ms/call (15.6x) at 2048x2048x4096; buffer itself unused (ws=0) - fp8run-STATE.md#563
0564 | STATE | DONE | dirty workspace (NaN/rand/previous-shape leftovers) gives bitwise-identical output vs zeroed on both panel shapes - fp8run-STATE.md#564
0565 | STATE | DONE | one workspace shared by two streams: no corruption (bitwise vs solo), no serialisation (wall ~= separate-ws arm) - fp8run-STATE.md#565
0566 | STATE | DONE | reported workspace = minimum usable = 0 bytes for every FP8 pick; canary shows no writes - fp8run-STATE.md#566
0567 | STATE | DONE | two saturating GEMMs on two streams: 0.562 ms vs 0.520 serial (no gain); fresh stream pairs pay ~5 ms first-concurrent-use cost - fp8run-STATE.md#567
0568 | STATE | DONE | throughput ceiling is 1 stream: 68.8k GEMM/s at 1 stream falling to 58.3k at 8 streams (512^3) - fp8run-STATE.md#568
0569 | STATE | DONE | large GEMMs starve small ones by saturation: small-GEMM event window 0.018 -> 0.132 ms under a K=32768 chain - fp8run-STATE.md#569
0570 | STATE | DONE | concurrent GEMMs bitwise identical to solo over 20 rounds (max rel 0.0) - fp8run-STATE.md#570
0571 | STATE | DONE | stream priority has no measurable effect (warmed redo: high 0.099-0.101 ms vs default 0.094-0.096); torch clamps +1 request to 0 - fp8run-STATE.md#571
0572 | STATE | DONE | launch order under 70% memory pressure changes no kernel (profiler-identical both orders) - fp8run-STATE.md#572
0573 | STATE | DONE | event dependency only serialises timing (0.672 ms dependent vs 0.519 independent); pick untouched - fp8run-STATE.md#573
0574 | STATE | DONE | fresh-process first call: torch 224.7 ms vs steady 0.0187; raw heuristic ~37 ms + first run ~5 ms vs steady 0.0074-0.209 - fp8run-STATE.md#574
0575 | STATE | DONE | per-shape first-call premium in a warm process: first 0.070-0.121 ms vs steady 0.017-0.042 (2-3.5x) - fp8run-STATE.md#575
0576 | STATE | DONE | each orientation pays its own first-call cost (Triton compiles 65-331 ms per variant; raw TT first run 43.4 ms vs 2.9-5.0 others) - fp8run-STATE.md#576
0577 | STATE | DONE | Triton JIT keys on constexpr config, not shape: new shape/K free (0.024-0.032 ms), new tile config recompiles (101.9 ms) - fp8run-STATE.md#577
0578 | STATE | DONE | Triton disk cache helps only partially: first call 451 ms cold, 408 warm-first-run, 189 warm-second-run - fp8run-STATE.md#578
0579 | STATE | DONE | heuristic first-use ~37 ms shape-independent: overhead ratio 5,700x the GEMM at 128^3, 200x at 2048x2048x4096 - fp8run-STATE.md#579
0580 | STATE | DONE | pre-warming with a different shape does not remove the target shape first-call premium; only same-shape pre-warm works - fp8run-STATE.md#580
0581 | STATE | DONE | cached buffers 0.0354 ms vs fresh-operand cycle 0.2259 (upper bound incl. generation); kernel time allocator-independent - fp8run-STATE.md#581
0582 | STATE | DONE | deliberate fragmentation changes neither kernel nor speed (0.0353 vs 0.0356 ms); addresses stay 512-aligned - fp8run-STATE.md#582
0583 | STATE | DONE | 30 free/realloc rounds: only 3 distinct addresses recycled, no time trend - fp8run-STATE.md#583
0584 | STATE | DONE | operand byte offsets 0..256 all run correctly at equal speed; allocator bases stay 512-aligned - fp8run-STATE.md#584
0585 | STATE | DONE | HIP graph capture works in all modes/lanes but replay is slower than direct (raw 0.053-0.059 vs 0.0154 ms; torch 0.0209 vs 0.0148) - fp8run-STATE.md#585
0586 | STATE | DONE | graph replay keeps the captured pick and reproduces direct results bitwise, batched calls included - fp8run-STATE.md#586
0587 | STATE | DONE | in-place input data updates need no re-capture: replay on mutated data bitwise correct - fp8run-STATE.md#587
0588 | STATE | DONE | mixed FP8+BF16 graph replays correctly per node (FP8 node bitwise) - fp8run-STATE.md#588
0589 | STATE | DONE | capture succeeds at workspace caps 0/32/256 MB in all modes (caveat: FP8 picks declare 0 workspace) - fp8run-STATE.md#589
0590 | STATE | DONE | persistent Triton kernel beats 64 launches 31.6x (0.0222 vs 0.7014 ms), bitwise identical - fp8run-STATE.md#590
0591 | STATE | DONE | B-operand cache residency worth ~0 (rotating 128 MB set = same-B); a 160 MB eviction write costs ~+7% for one call - fp8run-STATE.md#591
0592 | STATE | DONE | BF16 interleaving at 1:1 and 1:4 changes FP8 call time by <1% (and vice versa) - fp8run-STATE.md#592
0593 | STATE | DONE | interleaved FP8/BF16 picks identical to pure sequences (9587/5831 throughout) - fp8run-STATE.md#593
0594 | STATE | DONE | a BF16 call between FP8 calls resets nothing (second FP8 0.01812 vs 0.01852 ms control) - fp8run-STATE.md#594
0595 | STATE | DONE | the 13x post-BF16 slowdown is an event-timing artefact of an unfinished queue; with a sync the first FP8 call is normal (0.022 ms) - fp8run-STATE.md#595
0596 | STATE | DONE | handles share warm state: second handle first call 0.024 ms (vs 4.706 first handle); alternating costs nothing - fp8run-STATE.md#596
0597 | STATE | DONE | second handle changes no pick (9587/9570 on both handles, both shapes) - fp8run-STATE.md#597
0598 | STATE | DONE | destroy/recreate does not reset warm-up: recreated handle first call 0.034 ms vs original 4.706 - fp8run-STATE.md#598
0599 | STATE | DONE | pool occupancy 0-95% changes neither the torch-lane kernel nor its speed band - fp8run-STATE.md#599
0600 | STATE | DONE | no smaller-workspace kernel appears up to 95% occupancy (98% rung was a harness filler overshoot); failure at the limit is #641 OOM - fp8run-STATE.md#600
0601 | STATE | DONE | at a fixed pick, 85% memory pressure changes Triton FP8 time by 0.00000 ms (0.01728 both) - fp8run-STATE.md#601
0602 | STATE | DONE | memory-fraction limits of 0.5/0.25 above the working set change neither kernel nor time - fp8run-STATE.md#602
0603 | STATE | DONE | prior shapes do not move a later pick (target 9576 alone and after two other shapes) - fp8run-STATE.md#603
0604 | STATE | DONE | 60 intervening shapes evict nothing: target pick unchanged, re-pick 0.0119 ms ~= fresh 0.0120 - fp8run-STATE.md#604
0605 | STATE | DONE | library build swaps the whole pick space (ldd-verified side build: 9587->43837, 9576->43888, 9570->44092, 9564->43699) - fp8run-STATE.md#605
0606 | STATE | QUEUED | run path: two-process cross-build comparison; the one-process coexistence half closes wall-as-result
0607 | STATE | DONE | env before start (GSU 0/1, TUNING_MODE 0/1, unset) changes no pick on any panel shape - fp8run-STATE.md#607
0608 | STATE | DONE | env changes after load are inert: pick 9587 before/after set/after unset for both variables - fp8run-STATE.md#608
0609 | STATE | DONE | both lanes reach steady speed by call 3 at a fixed shape (torch 0.0942->0.0172; Triton 0.0415->0.0166) - fp8run-STATE.md#609
0610 | STATE | DONE | 3,000 calls: block medians 0.0344-0.0354 ms, no trend; edge temp 34->36 C - fp8run-STATE.md#610
0611 | STATE | DONE | idle gaps bring back a small first-call penalty: +64% after 60 s (0.0307 vs 0.0187), gone by the next call - fp8run-STATE.md#611
0612 | STATE | DONE | starting a process under load changes nothing systematic (first call 226.6 vs 224.2 ms; steady in the same band) - fp8run-STATE.md#612
0613 | STATE | DONE | a competing FP8 process changes neither pick (9564 during) nor time materially (0.0308 vs 0.0351/0.0443 ms) - fp8run-STATE.md#613
0614 | STATE | DONE | another process holding 80% VRAM: heuristic still 16 candidates, pick 9587, workspace granted 0, time unchanged - fp8run-STATE.md#614
0615 | STATE | DONE | two processes capturing graphs simultaneously: both succeed, replays bitwise (9.6/9.7 vs 8.8 ms solo) - fp8run-STATE.md#615
0616 | STATE | DONE | no capture mode blocks any lane: raw modes global/thread/relaxed all succeed; torch and Triton-in-graph capture succeed - fp8run-STATE.md#616
0617 | STATE | DONE | default vs created stream distinction is masked at saturation (second GEMM waits 1.77 vs 1.51 ms behind a 1.52 ms chain) - fp8run-STATE.md#617
0618 | STATE | DONE | splitting a mixed workload across named streams recovers only the smaller workload time (18.53 vs 18.80 ms serial) - fp8run-STATE.md#618
0619 | STATE | DONE | sync-per-call quadruples wall time (4.371 vs 1.106 ms per 100 calls); pick untouched - fp8run-STATE.md#619
0620 | STATE | DONE | stream sync vs device sync restart cost identical (0.01884 vs 0.01876 ms) - fp8run-STATE.md#620
0621 | STATE | DONE | launch-ahead to 50,000: enqueue cost flat ~9 us/call, final output bitwise at every depth - fp8run-STATE.md#621
0622 | STATE | DONE | deep queue (2,000 pending) changes no kernel: profiler-identical to empty queue - fp8run-STATE.md#622
0623 | STATE | DONE | no batched-vs-streams crossover: batched one-stream ~0.21 ms beats best singles arm 0.917 ms; streams only lose (S8 1.070) - fp8run-STATE.md#623
0624 | STATE | DONE | workspace sharing is degenerate: batched and single forms both need 0 bytes total - fp8run-STATE.md#624
0625 | STATE | DONE | shared vs per-shape workspace policies coincide: every shape reports 0 bytes, peak workspace memory 0 either way - fp8run-STATE.md#625
0626 | STATE | DONE | workspace placement (before vs after data buffers) changes nothing (0.015255 vs 0.015247 ms) - fp8run-STATE.md#626
0627 | STATE | DONE | zeroing the workspace between calls never changes output (dirty arms bitwise-equal, #564 data) - fp8run-STATE.md#627
0628 | STATE | DONE | canary bytes after the declared workspace unchanged on all shapes (declared size is 0; no writes observed) - fp8run-STATE.md#628
0629 | STATE | DONE | FP8 + BF16 sharing one workspace concurrently: both outputs bitwise vs solo - fp8run-STATE.md#629
0630 | STATE | DONE | cache kept vs cleared: no steady-state difference; the 243 ms keep-arm total was one first-call spike on a single call (diag-localised) - fp8run-STATE.md#630
0631 | STATE | DONE | mixed-shape sequence: cache-kept 2.690 ms vs empty_cache-per-call 2.699 ms - a wash - fp8run-STATE.md#631
0632 | STATE | DONE | pool grown by 4x1 GiB churn leaves small-GEMM time unchanged (0.01888 = 0.01888 ms); 41 segments/4.9 GiB reserved after - fp8run-STATE.md#632
0633 | STATE | DONE | dedicated MemPool works and is bitwise-stable but no steadier than the default pool (stdev 0.0172 vs 0.0109 ms) - fp8run-STATE.md#633
0634 | STATE | DONE | single-GEMM graph never breaks even: capture 0.229 ms, replay launch 0.01411 ms vs direct 0.00874 (negative saving) - fp8run-STATE.md#634
0635 | STATE | DONE | graph node parameter update impossible via public HIP API: GetNodes count says 1, array fetch and root-nodes say 0 - re-capture only - fp8run-STATE.md#635
0636 | STATE | DONE | captured graph pick equals fresh direct pick at every workspace cap (9587); replay flat across capture caps - fp8run-STATE.md#636
0637 | STATE | DONE | 10 fresh processes agree exactly on both shapes (9587 x10, 9576 x10) - fp8run-STATE.md#637
0638 | STATE | DONE | 30 repeated in-process picks on borderline shapes are constant (9576 x30; TT e5m2 1274 x30) - fp8run-STATE.md#638
0639 | STATE | DONE | alternating vs blocked shape order gives identical picks for both shapes - fp8run-STATE.md#639
0640 | STATE | DONE | a failed call leaves no residue in either lane (next pick/time/result identical to fresh) - fp8run-STATE.md#640
0641 | STATE | DONE | memory exhaustion fails the call outright (OOM, 76 MiB request) - no smaller-kernel fallback - fp8run-STATE.md#641
0642 | STATE | DONE | no preemption: high-priority short GEMM completes after the low-priority long chain; long outputs bitwise vs solo - fp8run-STATE.md#642
0643 | STATE | DONE | two processes share exactly fairly: 293,827 GEMMs each in 6 s vs 352,831 solo (83.3% each, 1.67x combined) - fp8run-STATE.md#643
0644 | STATE | DONE | no global-state leak: a normal call after an extreme-value call is identical to a fresh-process run - fp8run-STATE.md#644
0645 | STATE | DONE | no process-state drift: out= reuse stable over 50 rounds; 100-round chained accumulation bitwise equal reused vs fresh - fp8run-STATE.md#645
0646 | STATE | DONE | profiler on/off: same kernel, time in the same band (0.0350 ms off) - fp8run-STATE.md#646
0647 | STATE | DONE | memory-history recording costs +2.7% over 200 calls (2.352 vs 2.290 ms) - fp8run-STATE.md#647
0648 | STATE | DONE | under gdb the pick is unchanged (9587) at ~60x wall; rocprofv3 --stats csv invocation rejected (rc=1, usage); compute-sanitizer absent - fp8run-STATE.md#648
0649 | STATE | DONE | warm state survives hipDeviceReset: pick unchanged, first post-reset call 0.088 ms vs ~42 ms fresh-process - fp8run-STATE.md#649
0650 | STATE | QUEUED | run path: in-job analogues (process restart, idle-gap curves, day anchors); the reboot/suspend/system-transition half closes wall-as-result
0651 | ENV | DONE | raw first-run 321x steady, wall ~2680x - heuristic benchmarking - fp8run-ENV.md#651
0652 | ENV | DONE | negative by record: rocBLAS has no FP8 entry point (#444/#512) - fp8run-ENV.md#652
0653 | ENV | DONE | torch first call 224.7 ms vs 0.0187 steady = ~12000x; import 0.558 s excluded - fp8run-ENV.md#653
0654 | ENV | DONE | Triton cold 451 ms = ~262 compile (58%) + ~189 GPU/runtime cold - fp8run-ENV.md#654
0655 | ENV | DONE | cold decomposition: PIPECREATE ~0.07 ms; first-dispatch penalty ~3.0 ms at 256^3 sits in first execution, not pipeline creation - BATTERY-LOG.md session 3 (s3_c1.json)
0656 | ENV | DONE | calls to 95%: raw 2, torch 3, Triton 3 - fp8run-ENV.md#656
0657 | ENV | DONE | torch 95% at call 3 = 10.0 s wall at 1 s spacing - gap-dominated - fp8run-ENV.md#657
0658 | ENV | QUEUED | run path: in-job analogues (process restart, idle-gap curves, day anchors); the reboot/suspend/system-transition half closes wall-as-result
0659 | ENV | DONE | no inheritance: process B first call 224.56 ms = cold value - fp8run-ENV.md#659
0660 | ENV | DONE | after 45 s idle: +81% one call, output bitwise identical - fp8run-ENV.md#660
0661 | ENV | QUEUED | run path: in-job analogues (process restart, idle-gap curves, day anchors); the reboot/suspend/system-transition half closes wall-as-result
0662 | ENV | QUEUED | run path: in-job analogues (process restart, idle-gap curves, day anchors); the reboot/suspend/system-transition half closes wall-as-result
0663 | ENV | DONE | llama-server TTFT flat: busy 0.089-0.099 s, gap30 0.072, gap120 0.071 - fp8run-ENV.md#663
0664 | ENV | DONE | no throttle in 240 s either format; FP8 sclk med 2472/junc 93C, BF16 2570/99C - fp8run-ENV.md#664
0665 | ENV | DONE | equal watts (339 vs 340 median); FP8 213 vs BF16 129 TFLOPS at that power - fp8run-ENV.md#665
0666 | ENV | DONE | error bitwise-flat 42->99C junction - numerics do not move with temperature - fp8run-ENV.md#666
0667 | ENV | DONE | ranking flips between 300 W (tie) and 260 W (e5m2 leads); throughput flat 340->300 W, steps down at 260/238 W - battery session 5 cap sweep, s5_power.json
0668 | ENV | DONE | YES inversion: e4m3 leads at 340 W (233.8 vs 232.0 TF), tie 300 W, e5m2 leads at 260/238 W - battery session 5
0669 | ENV | QUEUED | runs when Cory is home; his Jan 1 zero-blocked order counted as the go, flagged for his veto
0670 | ENV | QUEUED | run path: checkpointed chunked runs across sessions (the 7200 s agent cap is a scheduling fact, not a block)
0671 | ENV | QUEUED | run path: checkpointed chunked runs across sessions (the 7200 s agent cap is a scheduling fact, not a block)
0672 | ENV | DONE | 1000 runs: medians 0.0349->0.0333 ms, slope -0.00026 ms/100 - slight speedup - fp8run-ENV.md#672
0673 | ENV | DONE | passive only: peak-efficiency clock point not identifiable without clock control; boost point 0.63 TF/W - fp8run-ENV.md#673
0674 | ENV | DONE | junction plateau gap ~0C (e4m3 93-94, e5m2 94) - fp8run-ENV.md#674
0675 | ENV | DONE | L2 pre-warm removes ~0% - first call 224.58 ms = cold - fp8run-ENV.md#675
0676 | ENV | DONE | translation share ~0 both footprints; FP8 cold wall 41 ms vs BF16 195.5 ms - fp8run-ENV.md#676
0677 | ENV | QUEUED | run path: in-job analogues (process restart, idle-gap curves, day anchors); the reboot/suspend/system-transition half closes wall-as-result
0678 | ENV | QUEUED | closes with the wall as the RESULT: physical airflow/ambient manipulation has no in-job leg (the wall is the finding)
0679 | ENV | QUEUED | closes with the wall as the RESULT: physical airflow/ambient manipulation has no in-job leg (the wall is the finding)
0680 | ENV | DONE | cold first-call output bitwise = warm (rel 0.0) - fp8run-ENV.md#680
0681 | ENV | DONE | cold pick = warm pick on all probed shapes (9587) - fp8run-ENV.md#681
0682 | ENV | DONE | no pick flip across 18 probes over 42->99C; no throttle point reached - fp8run-ENV.md#682
0683 | ENV | DONE | no pick change at any cap 340->238 W in the torch lane: TFLOPS tracks sclk smoothly, no discontinuity (indirect evidence, no solution-ID readout) - battery session 5
0684 | ENV | DONE | boost residency ~100% both formats (sclk median = 98% of max) - fp8run-ENV.md#684
0685 | ENV | DONE | domains independent: mclk climbs to 1258 under FP8, pinned 772 under BF16 - W31 - fp8run-ENV.md#685
0686 | ENV | DONE | no oscillation at 2 s grain; sclk in ~2% band, rates vary <=3% - fp8run-ENV.md#686
0687 | ENV | DONE | VRAM-resident operands bitwise-clean after soaks, mem 59->84C - fp8run-ENV.md#687
0688 | ENV | DONE | FP8 cold proportionally better: first-run 321x vs BF16 ~9400x - fp8run-ENV.md#688
0689 | ENV | DONE | BF16 pre-warm removes 37% (224.7 -> 142.7 ms); rest is FP8-specific benchmarking - fp8run-ENV.md#689
0690 | ENV | DONE | warmth never expires in-process: 120/300 s gaps cost only ~5-16 us wake term - fp8run-ENV.md#690
0691 | ENV | DONE | inherited warmth 0% - fresh process pays full 224.56 ms - fp8run-ENV.md#691
0692 | ENV | DONE | split 100/0 process-side: restart repays all, device reset repays ~0 (#649) - fp8run-ENV.md#692
0693 | ENV | DONE | wake ranked: raw ~5-16 us < torch +80% one call < Triton (compile-bound only) - fp8run-ENV.md#693
0694 | ENV | DONE | idle-gap first-token penalty ~0 ms (gap120 TTFT 0.071 vs busy 0.089-0.099 s) - fp8run-ENV.md#694
0695 | ENV | DONE | reload fully back: load2 2.0 s = load1, TTFT = busy baseline - fp8run-ENV.md#695
0696 | ENV | DONE | second process under contention pays full penalty: 226.6 vs 224.2 ms solo (#612) - fp8run-ENV.md#696
0697 | ENV | DONE | error tails identical pre/ramp/post-soak - bitwise at every point - fp8run-ENV.md#697
0698 | ENV | DONE | RAS counters not exposed: headers only, unchanged across ~35 min of soaks - fp8run-ENV.md#698
0699 | ENV | DONE | locking clocks does NOT reduce variance: perflevel-high std 0.59 TF vs auto std 0.15 TF (2048^3 FP8) - battery session 5
0700 | ENV | DONE | WALL: no voltage-offset interface exists on this stack (pp_od_clk_voltage absent, rocm-smi has no voltage control); undervolt margin not measurable - battery session 5
0701 | ENV | DONE | WALL verified: rocm-smi --setoverdrive reports 'Not supported on the given system' on all GPUs; overclock margin not expressible (earlier hash ladder vacuous, knob never moved) - battery session 5, s5_701fix.json
0702 | ENV | QUEUED | run path: coarse rocm-smi power-trace leg runs; the fast-trace half closes wall-as-result (instrument absent; an external meter is a purchase, Cory's call)
0703 | ENV | DONE | tie: both at power limit by first loaded sample (<2.2 s) - fp8run-ENV.md#703
0704 | ENV | DONE | CPU +17.9C across the thermal job (52.0 -> 69.9); GPU heat + shared host work - fp8run-ENV.md#704
0705 | ENV | DONE | spread across heat cycles exactly zero - all cells bitwise - fp8run-ENV.md#705
0706 | ENV | QUEUED | run path: checkpointed chunked runs across sessions (the 7200 s agent cap is a scheduling fact, not a block)
0707 | ENV | DONE | instruction-side share ~0% - trivial-kernel pre-warm removes nothing - fp8run-ENV.md#707
0708 | ENV | DONE | pipeline cache (8,200 B) cuts ~1.2 ms of the first-dispatch penalty (FIRST 21.6 -> 20.4 ms); creation itself is free with or without cache - BATTERY-LOG.md session 3 (s3_c1.json)
0709 | ENV | DONE | autotune share 0 by construction (fixed-config kernel); cold cost is plain JIT - fp8run-ENV.md#709
0710 | ENV | DONE | fixed-algorithm arm impossible (no torch preselect API); search <= ~18% of torch penalty - fp8run-ENV.md#710
0711 | ENV | DONE | negative by record: no rocBLAS FP8 solutions exist to load (#444/#512) - fp8run-ENV.md#711
0712 | ENV | DONE | cross-lane transfer zero both directions (225.16 ms / 188.43 ms = own cold values) - fp8run-ENV.md#712
0713 | ENV | DONE | no fragmentation penalty after 300 s / 1.87M varied calls; baseline faster, bitwise - fp8run-ENV.md#713
0714 | ENV | DONE | FP8 workspace 0 B at every probe; allocator reserved grew 100 MB -> 1.58 GB (not workspace) - fp8run-ENV.md#714
0715 | ENV | DONE | sensor lag <2 s (sampler grain); junction tracks power step within one interval - fp8run-ENV.md#715
0716 | ENV | DONE | throughput settled 245->204 TF (sclk 2239->1726 MHz) within one measurement window (<= ~11 s) after a 340->240 W mid-run step - battery session 5
0717 | ENV | DONE | fixed fan does not stabilize clocks: bursty-load sclk std auto 147 MHz vs fixed-70% 157 MHz - battery session 5
0718 | ENV | DONE | junction is the binding sensor (93-100C, ~85-90% to cap); no limit engaged - fp8run-ENV.md#718
0719 | ENV | QUEUED | closes with the wall as the RESULT: physical airflow/ambient manipulation has no in-job leg (the wall is the finding)
0720 | ENV | QUEUED | run path: in-job analogues (process restart, idle-gap curves, day anchors); the reboot/suspend/system-transition half closes wall-as-result
0721 | ENV | QUEUED | run path: in-job analogues (process restart, idle-gap curves, day anchors); the reboot/suspend/system-transition half closes wall-as-result
0722 | ENV | DONE | cold cost shared: 8 concurrent firsts 28.6 ms vs 239.6 ms sequential - fp8run-ENV.md#722
0723 | ENV | DONE | no bursts needed: wake term ~5-8 us after 60 s gaps, duty cycle zero - fp8run-ENV.md#723
0724 | ENV | DONE | soaking format irrelevant: probe 0.04656 (FP8 soak) vs 0.04592 ms (BF16 soak) - fp8run-ENV.md#724
0725 | ENV | DONE | error during clock ramp bitwise = settled-clock error - fp8run-ENV.md#725
0726 | ENV | DONE | 0 ranking flips over 6 cap alternations (340<->260 W); e5m2 led at both caps at 2048^3 - battery session 5
0727 | ENV | QUEUED | run path: in-job analogues (process restart, idle-gap curves, day anchors); the reboot/suspend/system-transition half closes wall-as-result
0728 | ENV | QUEUED | run path: coarse rocm-smi power-trace leg runs; the fast-trace half closes wall-as-result (instrument absent; an external meter is a purchase, Cory's call)
0729 | ENV | DONE | secondary decay ~0 %/min; plateau throughput varies <=1-3%, no trend - fp8run-ENV.md#729
0730 | ENV | QUEUED | run path: a later day now exists; runs as a two-day anchor leg
0731 | ERR | DONE | tail is Gaussian-weight: max/mean 5.51, p99/mean 3.27 - fp8run-ERR.md#731
0732 | ERR | DONE | e5m2 tail relatively worse at the max (6.00 vs 5.51); p99 a wash - fp8run-ERR.md#732
0733 | ERR | DONE | bias indistinguishable from zero (t=-0.17) - fp8run-ERR.md#733
0734 | ERR | DONE | both formats bias ~0, same sign, same size - fp8run-ERR.md#734
0735 | ERR | DONE | granularity does not change bias at matched mean (all ~0) - fp8run-ERR.md#735
0736 | ERR | DONE | channels independent: mean cross-channel corr -0.003 - fp8run-ERR.md#736
0737 | ERR | DONE | rows independent: mean corr +0.002 - fp8run-ERR.md#737
0738 | ERR | DONE | positional corr ~0.013 at d=1, gone by d=4 - fp8run-ERR.md#738
0739 | ERR | DONE | error exactly linear in input magnitude (rel exponent 0) - fp8run-ERR.md#739
0740 | ERR | DONE | sign-symmetric bitwise: err(-A) = -err(A) - fp8run-ERR.md#740
0741 | ERR | DONE | contribution follows the element pair, not the slot (perm corr 1.0) - fp8run-ERR.md#741
0742 | ERR | DONE | no periodic component: spectral peak/median 1.24 - fp8run-ERR.md#742
0743 | ERR | DONE | no tile-boundary alignment on GPU: ratio 1.02 (64) / 1.00 (128) - fp8run-ERR.md#743
0744 | ERR | DONE | logits carry more error than value path: 0.0513 vs 0.0379 rel (real Wq/Wk/Wv) - fp8run-ERR.md#744
0745 | ERR | DONE | up = down in size (0.0374 both); down tail p99 1.72x up - fp8run-ERR.md#745
0746 | ERR | DONE | worst element predicts flips better than mean: corr 0.52 vs 0.20 - fp8run-ERR.md#746
0747 | ERR | DONE | random walk across layers: exponent 0.497 - fp8run-ERR.md#747
0748 | ERR | DONE | summed paths add as independent noise: 0.3345 vs 0.3349 predicted - fp8run-ERR.md#748
0749 | ERR | DONE | no outlier channels: top 1% hold 1.09% of energy - fp8run-ERR.md#749
0750 | ERR | DONE | symmetric pos/neg tails (<0.6% difference) - fp8run-ERR.md#750
0751 | ERR | DONE | fingerprint = round-to-nearest-even, not truncation - fp8run-ERR.md#751
0752 | ERR | DONE | tail is granularity-blind at matched mean (p99 within 1%) - fp8run-ERR.md#752
0753 | ERR | DONE | adversarial tail 842x via outlier-row scale capture, mean ordinary - fp8run-ERR.md#753
0754 | ERR | DONE | rare vs common embedding rows identical (0.02255 vs 0.02252) - fp8run-ERR.md#754
0755 | ERR | DONE | excess kurtosis ~0 both formats (0.041 / 0.022) - Gaussian - fp8run-ERR.md#755
0756 | ERR | DONE | skew ~0 both formats - fp8run-ERR.md#756
0757 | ERR | DONE | unimodal: 2-component fit buys 3.5 nats = noise - fp8run-ERR.md#757
0758 | ERR | DONE | subnormal band rel err 7.4% vs 2.2% normal, max 33% - fp8run-ERR.md#758
0759 | ERR | DONE | no approach cliff: rel RMS flat 0.0264 across headroom sweep - fp8run-ERR.md#759
0760 | ERR | DONE | 4.74% of lowest-band values round to zero; survivors 9.4% rel err - fp8run-ERR.md#760
0761 | ERR | DONE | token-to-token err corr weak and non-decaying (lag1 0.178, lag4 0.225) - fp8run-ERR.md#761
0762 | ERR | DONE | cross-element corr ~0 despite shared weights - fp8run-ERR.md#762
0763 | ERR | DONE | weights-only and activations-only are statistical twins - fp8run-ERR.md#763
0764 | ERR | DONE | error variance independent of output magnitude - additive, not multiplicative - fp8run-ERR.md#764
0765 | ERR | DONE | 4.84% of outputs: small abs err but >10% rel err, all at small |output| - fp8run-ERR.md#765
0766 | ERR | DONE | error deflates with sparsity; all-zero edge = exactly 0 - fp8run-ERR.md#766
0767 | ERR | DONE | one non-finite code poisons exactly its output row (128/128), no spread - fp8run-ERR.md#767
0768 | ERR | DONE | saturation symmetric: 1344.0 both signs (e4m3fn); e5m2 Inf both signs - fp8run-ERR.md#768
0769 | ERR | DONE | lattice gaps exact vs theory in all swept bins - fp8run-ERR.md#769
0770 | ERR | DONE | no bias drift with scale (invariant -0.000818 of mean-abs) - fp8run-ERR.md#770
0771 | ERR | DONE | offset manufactures bias + error: +4 offset -> bias 0.034, mean err 6x - fp8run-ERR.md#771
0772 | ERR | DONE | e4m3/e5m2 errors ANTI-correlated: rho = -0.239 (W34) - fp8run-ERR.md#772
0773 | ERR | DONE | deterministic averaging removes nothing; SR passes fall ~1/sqrt(n) - fp8run-ERR.md#773
0774 | ERR | DONE | residual stream error grows as random walk (exponent 0.491), no saturation - fp8run-ERR.md#774
0775 | ERR | DONE | softmax contracts: logit p99 0.168 -> prob p99 0.00138 - fp8run-ERR.md#775
0776 | ERR | DONE | ranking damage tracks mean error smoothly (top5 kept 4.80 @ 0.188) - fp8run-ERR.md#776
0777 | ERR | DONE | argmax flips live in the smallest margin quintiles (21.2% / 3.8% / 0 / 0 / 0) - fp8run-ERR.md#777
0778 | ERR | DONE | calibration mismatch costs 5.4x error, 8x bias, 0.45% saturation - fp8run-ERR.md#778
0779 | ERR | DONE | heavy-tail inputs double the max/mean (10.39 vs 5.51), body untouched - fp8run-ERR.md#779
0780 | ERR | DONE | input correlation fattens tail ~60% (p99/mean 3.24 -> 5.16 at rho 0.9) - fp8run-ERR.md#780
0781 | ERR | DONE | outlier damage confined to its row (11.7x), spread across its channels - fp8run-ERR.md#781
0782 | ERR | DONE | channel-position profile flat (edge/middle 0.9995) - fp8run-ERR.md#782
0783 | ERR | DONE | error follows the channel, not the position (permuted-back corr 1.0) - fp8run-ERR.md#783
0784 | ERR | DONE | bit-reproducible in both lanes: 0 differing elements - fp8run-ERR.md#784
0785 | ERR | DONE | lanes produce the SAME error: cross-lane corr 1.000000, biases equal - fp8run-ERR.md#785
0786 | ERR | DONE | accumulation order changes nothing (seq/pairwise/Kahan/fp64 agree to 5th decimal) - fp8run-ERR.md#786
0787 | ERR | DONE | accumulation precision moves size ~1-2% at bf16, shape not at all - fp8run-ERR.md#787
0788 | ERR | DONE | no lane offers SR; dithered cast: bias not removed, mean +43%, tail +45% - fp8run-ERR.md#788
0789 | ERR | DONE | no autograd for _scaled_mm; hand-rolled grad GEMMs match forward shape - fp8run-ERR.md#789
0790 | ERR | DONE | transposed computation bitwise identical in the reference - fp8run-ERR.md#790
0791 | ERR | DONE | large errors isolated: mean cluster 1.014 vs 1.010 independent - fp8run-ERR.md#791
0792 | ERR | DONE | error correlates with channel weight norm: rho +0.51 - fp8run-ERR.md#792
0793 | ERR | DONE | error correlates with token activation norm: rho +0.57, R2 0.32 - fp8run-ERR.md#793
0794 | ERR | DONE | no superlinear interaction; both-small is the costly regime (8.6%) - fp8run-ERR.md#794
0795 | ERR | DONE | sign flips only in the smallest magnitude octile (8.9%, else 0%) - fp8run-ERR.md#795
0796 | ERR | DONE | near-zero outputs: median rel err 86%, p90 469% - fp8run-ERR.md#796
0797 | ERR | DONE | absolute error cancellation-blind; relative = reciprocal of survival - fp8run-ERR.md#797
0798 | ERR | DONE | relative error K-invariant: independent per-term errors - fp8run-ERR.md#798
0799 | ERR | DONE | normalisation a non-event for error shape - fp8run-ERR.md#799
0800 | ERR | DONE | tail is exponential-type: Hill 0.112 / 0.084 - fp8run-ERR.md#800
0801 | ERR | DONE | max grows logarithmically (0.847 -> 0.975 -> 1.053 per decade) - fp8run-ERR.md#801
0802 | ERR | DONE | no binade holds systematic bias (max 11% of bin mean err, thinnest bin) - fp8run-ERR.md#802
0803 | ERR | DONE | patterned mantissas cheaper: 49% exact, mean err -5.5% - fp8run-ERR.md#803
0804 | ERR | DONE | exactly representable inputs -> exactly zero error through the GEMM - fp8run-ERR.md#804
0805 | ERR | DONE | midpoints: ties-to-even on all 126 cases, no exceptions - fp8run-ERR.md#805
0806 | ERR | DONE | sign of zero dropped in storage, changes 0 GPU outputs - fp8run-ERR.md#806
0807 | ERR | DONE | expert error tracks expert scale, not popularity; shared ~ per-expert within 0.1% - fp8run-ERR.md#807
0808 | ERR | DONE | router flips are a margin story: 16.5% in lowest quintile, 0% above - fp8run-ERR.md#808
0809 | ERR | DONE | cache retrieval error flat vs position/age in both scale modes - fp8run-ERR.md#809
0810 | ERR | DONE | first positions above mean but inside ordinary spread - not established (W35) - fp8run-ERR.md#810
0811 | ERR | DONE | injection position irrelevant in one attention layer (shift ~0.0004 all positions) - fp8run-ERR.md#811
0812 | ERR | DONE | late-layer injection hurts more on a contractive stack (early erased to <1e-7) - fp8run-ERR.md#812
0813 | ERR | DONE | shaped noise reproduces FP8 downstream effect (0.10536 vs 0.10519 rel) - fp8run-ERR.md#813
0814 | ERR | DONE | Gaussian noise = FP8 damage at matched variance (flips 7 vs 10) - fp8run-ERR.md#814
0815 | ERR | DONE | uniform noise = FP8 damage at matched variance (flips 6 vs 10) - fp8run-ERR.md#815
0816 | ERR | DONE | error overwhelmingly perpendicular: parallel energy share 0.7% - fp8run-ERR.md#816
0817 | ERR | DONE | mild tilt to top singular directions (1.76x flat) - fp8run-ERR.md#817
0818 | ERR | DONE | 79.5% of error energy lives outside the top-32 signal subspace - fp8run-ERR.md#818
0819 | ERR | DONE | error matrix full-rank: spectral/Frobenius 0.137 ~ random-matrix value - fp8run-ERR.md#819
0820 | ERR | DONE | effective rank 121/256 for 90% energy - no low-rank shortcut - fp8run-ERR.md#820
0821 | ERR | DONE | covariance near-independent: top eig share 1.87%, eff rank 113 - fp8run-ERR.md#821
0822 | ERR | DONE | tail survives channel normalisation - a shape property, not scale artefact - fp8run-ERR.md#822
0823 | ERR | DONE | clipping helps mean AND tail together on Gaussian data (no tradeoff) - fp8run-ERR.md#823
0824 | ERR | DONE | proportional shift under delayed scaling: zero transient (scale-invariance) - fp8run-ERR.md#824
0825 | ERR | DONE | 140x amax spike contaminates zero subsequent batches in e4m3 - fp8run-ERR.md#825
0826 | ERR | DONE | no recovery curve to measure: post-outlier error = baseline at every step - fp8run-ERR.md#826
0827 | ERR | DONE | within-block error profile flat (last/first 0.998) - fp8run-ERR.md#827
0828 | ERR | DONE | small block elements: rel err 3.5x, abs err smallest in block - fp8run-ERR.md#828
0829 | ERR | DONE | pooled histogram = per-scale mixture; no pooled-only features - fp8run-ERR.md#829
0830 | ERR | DONE | interaction share 0.19% - weight and activation errors strictly additive - fp8run-ERR.md#830
0831 | ERR | DONE | offset-induced increment +0.95 mean err at +4 offset (same cell as 771) - fp8run-ERR.md#831
0832 | ERR | DONE | batch leak is only the shared scale (+7.5%); fixed-scale GPU arm bitwise identical - fp8run-ERR.md#832
0833 | ERR | DONE | no wavefront periodicity: profile CV 1.3-3.6% at periods 32-256 - fp8run-ERR.md#833
0834 | ERR | DONE | prob L1 err regime-tied (0.0226 both); e5m2 protects small weights relatively - fp8run-ERR.md#834
0835 | ERR | DONE | e4m3 relative err gradient 9.6x small-vs-large weights; e5m2 flat - fp8run-ERR.md#835
0836 | ERR | DONE | heads err independently: cross-head corr 0.009 - fp8run-ERR.md#836
0837 | ERR | DONE | FP8 sharpens distributions: entropy shift -0.0073 (e4m3), -0.0578 (e5m2) - fp8run-ERR.md#837
0838 | ERR | DONE | paired symmetry breaking exactly 0.0 - fp8run-ERR.md#838
0839 | ERR | DONE | no frequency preference: tone rel err ~0.011 at 3/40/120 cycles - fp8run-ERR.md#839
0840 | ERR | DONE | median-of-runs removes nothing (deterministic); SR median-of-9 cuts tail 2.5x - fp8run-ERR.md#840
0841 | ERR | DONE | rare inputs carry 6x the error (mean and p999) - fp8run-ERR.md#841
0842 | ERR | DONE | context moves a fixed token error little: CV 6.1% - fp8run-ERR.md#842
0843 | ERR | DONE | no boundary effect beyond the block tax (2.16% vs 1.86% rel) - fp8run-ERR.md#843
0844 | ERR | DONE | error confidence-blind: flat across confidence quintiles - fp8run-ERR.md#844
0845 | ERR | DONE | distances preserved 25x better than per-element prediction (0.21% vs 5.3%) - fp8run-ERR.md#845
0846 | ERR | DONE | angular distortion 0.0029 rad (0.17 deg) - fp8run-ERR.md#846
0847 | ERR | DONE | two-layer joint error = independent prediction (0.999) - no cancellation premium - fp8run-ERR.md#847
0848 | ERR | DONE | catastrophes explained by input magnitude alone (norm 5.6x, kurtosis identical) - fp8run-ERR.md#848
0849 | ERR | DONE | recurrent loop grows as random walk (5.2x over 30 steps ~ sqrt(30)), no runaway - fp8run-ERR.md#849
0850 | ERR | DONE | match point does not exist: e5m2 floor ~2x e4m3 at every granularity; flips track size - fp8run-ERR.md#850
0851 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0852 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0853 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0854 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0855 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0856 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0857 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0858 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0859 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0860 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0861 | INPUT | ANSWERED | settled by FP8 Hammer F7 (fp8-hammer/f7-hostile-inputs-results.md): denormal-heavy and hostile fills in FP8 - no hangs/stalls, worst rel-L2 1.6e-4, denormals exact
0862 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0863 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0864 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0865 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0866 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0867 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0868 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0869 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0870 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0871 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0872 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0873 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0874 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0875 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0876 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0877 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0878 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0879 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0880 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0881 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0882 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0883 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0884 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0885 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0886 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0887 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0888 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0889 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0890 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0891 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0892 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0893 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0894 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0895 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0896 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0897 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0898 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0899 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0900 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0901 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0902 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0903 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0904 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0905 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0906 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0907 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0908 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0909 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0910 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0911 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0912 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0913 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0914 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0915 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0916 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0917 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0918 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0919 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0920 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0921 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0922 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0923 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0924 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0925 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0926 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0927 | INPUT | DONE | prompt-class captures: math E4M3 0.5717 < prose 0.6630, amax spread identical - fp8run-INPUT-s9.md
0928 | INPUT | DONE | multilingual does not widen: amax spread flat, E4M3 error BELOW English for all 5 languages - fp8run-INPUT-s9.md
0929 | INPUT | DONE | premise inverted: repetition has the HIGHEST E4M3 error (0.7196) - fp8run-INPUT-s9.md
0930 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0931 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0932 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0933 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0934 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0935 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0936 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0937 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0938 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0939 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0940 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0941 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0942 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0943 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0944 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0945 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0946 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0947 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0948 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0949 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0950 | INPUT | DONE | session 8 INPUT batch - fp8run-INPUT.md
0951 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0952 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0953 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0954 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0955 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0956 | SPARSE | DONE | 2:4 skipping storage numerics: skip-only rel-L2 0.3549 for every format (fp64-mask control); skipping carries ~99.5% of error energy even in FP8 - BATTERY-LOG.md session 3 (s3_layer2.json)
0957 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0958 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0959 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0960 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0961 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0962 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0963 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0964 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0965 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0966 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0967 | SPARSE | DONE | session 8 SPARSE standard batch - fp8run-SPARSE-std.md
0968 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0969 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0970 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0971 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0972 | SPARSE | DONE | session 8 SPARSE standard batch - fp8run-SPARSE-std.md
0973 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0974 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0975 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0976 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0977 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0978 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0979 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0980 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0981 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0982 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0983 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0984 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0985 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0986 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0987 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0988 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0989 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0990 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0991 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0992 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0993 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0994 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0995 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0996 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0997 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
0998 | SPARSE | DONE | session 8 SPARSE standard batch - fp8run-SPARSE-std.md
0999 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1000 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1001 | SPARSE | DONE | session 8 SPARSE standard batch - fp8run-SPARSE-std.md
1002 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1003 | SPARSE | DONE | session 8 SPARSE standard batch - fp8run-SPARSE-std.md
1004 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1005 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1006 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1007 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1008 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1009 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1010 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1011 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1012 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1013 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1014 | SPARSE | DONE | session 8 SPARSE standard batch - fp8run-SPARSE-std.md
1015 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1016 | SPARSE | DONE | session 8 SPARSE standard batch - fp8run-SPARSE-std.md
1017 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1018 | SPARSE | DONE | skip/dense error ratio answered: E4M3FN 12.05x, E5M2 6.74x, FP16 1710.9x - FP8's ratio is ~140x smaller than FP16's but 12x is not small; closed 2:4 verdict stands - BATTERY-LOG.md session 3 (s3_layer2.json)
1019 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1020 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1021 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1022 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1023 | SPARSE | DONE | session 8 SPARSE standard batch - fp8run-SPARSE-std.md
1024 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1025 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1026 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1027 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1028 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1029 | SPARSE | DONE | session 8 SPARSE standard batch - fp8run-SPARSE-std.md
1030 | SPARSE | DONE | session 8 SPARSE batch - fp8run-SPARSE.md
1031 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1032 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1033 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1034 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1035 | CALIB | DONE | math calibration generalises (~9% tax on prose) - fp8run-CALIB-s9.md
1036 | CALIB | DONE | non-English calibration share: English error flat to 75%, doubles at 100% - fp8run-CALIB-s9.md
1037 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1038 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1039 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1040 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1041 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1042 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1043 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1044 | CALIB | DONE | session 8 CALIB standard batch - fp8run-CALIB-std.md
1045 | CALIB | DONE | session 8 CALIB standard batch - fp8run-CALIB-std.md
1046 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1047 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1048 | CALIB | DONE | session 8 CALIB standard batch - fp8run-CALIB-std.md
1049 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1050 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1051 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1052 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1053 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1054 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1055 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1056 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1057 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1058 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1059 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1060 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1061 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1062 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1063 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1064 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1065 | CALIB | DONE | uniform language mix beats deployment-matched on every language - fp8run-CALIB-s9.md
1066 | CALIB | DONE | session 8 CALIB standard batch - fp8run-CALIB-std.md
1067 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1068 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1069 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1070 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1071 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1072 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1073 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1074 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1075 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1076 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1077 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1078 | CALIB | DONE | session 8 CALIB standard batch - fp8run-CALIB-std.md
1079 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1080 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1081 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1082 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1083 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1084 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1085 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1086 | CALIB | DONE | own-source calibration best on own class; gen-fitted worst on prose (+20%) - fp8run-CALIB-s9.md
1087 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1088 | CALIB | DONE | session 8 CALIB standard batch - fp8run-CALIB-std.md
1089 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1090 | CALIB | DONE | session 8 CALIB batch - fp8run-CALIB.md
1091 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1092 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1093 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1094 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1095 | MIXED | DONE | FP8-attention/BF16-MLP split preserves nothing over all-FP8 at ctx 2048 (miniature) - fp8run-ATTN-s9.md
1096 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1097 | MIXED | DONE | INT8 KV needle loss marginally worst of bf16/int8/fp8 KV; no reason to prefer int8 - fp8run-ATTN-s9.md
1098 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1099 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1100 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1101 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1102 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1103 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1104 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1105 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1106 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1107 | MIXED | DONE | split execution at vehicle scale buys nothing: split BF16 0.320 ms ~ all-CPU 0.318 vs all-GPU 0.214; transfer (0.055) eats the FFN gain; FP8 attention 0.312 (no change) - BATTERY-LOG.md session 3 (s3_c4c5b.json)
1108 | MIXED | DONE | literal form WALL: llama.cpp has no phase split (prefill/decode cannot split across backends); nearest leg (layer split ROCm0+Vulkan0) ran slower than either solo lane (gen 1037.7 t/s vs 1358/2433) - battery session 5
1109 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1110 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1111 | MIXED | DONE | session 9 fixture verdict - fp8run-MIXED-s9.md#1111
1112 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1113 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1114 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1115 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1116 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1117 | MIXED | DONE | multimodal FP8: vision logit dmg 0.0020, language 0.0139, projector alone seam dmg 0.0251 (highest/module) but logit dmg only 0.0021 - decoder absorbs seam error - BATTERY-LOG.md session 3 (s3_c4c5b.json)
1118 | MIXED | DONE | two-process split pays cast traffic + per-call overhead at the seam; no win measured - fp8run-MIXED-s9.md
1119 | MIXED | DONE | FP8 draft + BF16 verify: 63.3 tok/s vs 86.0 BF16 draft, 382.4 plain - fp8run-SERVE-s9.md
1120 | MIXED | DONE | FP8 draft + FP8 verifier + fallback is the slowest spec configuration (49.0 tok/s) - fp8run-SERVE-s9.md
1121 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1122 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1123 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1124 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1125 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1126 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1127 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1128 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1129 | MIXED | DONE | no fused mixed-format kernel exists; uniform batching wins by construction - fp8run-MIXED-s9.md
1130 | MIXED | DONE | FP8-prefill/BF16-decode is the better split on time and quality - fp8run-MIXED-s9.md
1131 | MIXED | DONE | BF16-prefill/FP8-decode diverges from token 0, not gradually - fp8run-MIXED-s9.md
1132 | MIXED | DONE | BF16 runway protects only at 32 tokens (0.842); 8 tokens no protection (0.461 vs 0.512) - fp8run-ATTN-s9.md
1133 | MIXED | DONE | decoder-side FP8 costs ~5x encoder-side (logit dmg 0.0163 vs 0.0033; top-1 0.938 vs 0.969); entropy unmoved in both arms - damage shows as top-1 flips (vehicle proxies) - BATTERY-LOG.md session 3 (s3_c4c5b.json)
1134 | MIXED | DONE | cross-attn-only FP8 dmg 0.0062 < self-attn-only 0.0090 < all-FP8 0.0169; near-additive - cross-attention is the cheaper FP8 site - BATTERY-LOG.md session 3 (s3_c4c5b.json)
1135 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1136 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1137 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1138 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1139 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1140 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1141 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1142 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1143 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1144 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1145 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1146 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1147 | MIXED | DONE | session 9 fixture verdict - fp8run-MIXED-s9.md#1147
1148 | MIXED | DONE | switch direction does not decide; FP8-phase residue caps recovery at ~28% both ways - fp8run-MIXED-s9.md
1149 | MIXED | DONE | distillation miniature (train_distill.py): FP8 student inherits teacher errors at the BF16 rate - fp8run-MIXED-s9.md
1150 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1151 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1152 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1153 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1154 | MIXED | DONE | Triton/llama split pays full weight re-layout per switch; not viable for chat traffic - fp8run-MIXED-s9.md
1155 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1156 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1157 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1158 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1159 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1160 | MIXED | DONE | per-position damage: image side flat ~0.0026 all 16 positions; text side 0.0117-0.0188 (~5x, peak at position 0), no positional blow-up - BATTERY-LOG.md session 3 (s3_c4c5b.json)
1161 | MIXED | DONE | session 9 fixture verdict - fp8run-MIXED-s9.md#1161
1162 | MIXED | DONE | early-block vs late-block FP8 placement is a wash on the miniature - fp8run-ATTN-s9.md
1163 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1164 | MIXED | DONE | queue-depth switching collapses to the pure policy when step curves never cross - fp8run-MIXED-s9.md
1165 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1166 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1167 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1168 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1169 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1170 | MIXED | DONE | paged KV x format is a bytes-per-page effect only (2x density) - fp8run-MIXED-s9.md
1171 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1172 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1173 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1174 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1175 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1176 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1177 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1178 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1179 | MIXED | DONE | session 9 fixture verdict - fp8run-MIXED-s9.md#1179
1180 | MIXED | DONE | continuous batching never mixes formats in one launch (both engines) - fp8run-MIXED-s9.md
1181 | MIXED | DONE | cross-precision prefix sharing works only through dequantisation (cost <=0.01 loss) - fp8run-SERVE-s9.md
1182 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1183 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1184 | MIXED | DONE | FP8 first stage bottlenecks the pipeline exactly in its weak phases - fp8run-MIXED-s9.md
1185 | MIXED | QUEUED | run every leg the box supports; the tensor-parallel leg closes with the wall as the RESULT (single-GPU box is a finding, not a block)
1186 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1187 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1188 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1189 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1190 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1191 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1192 | MIXED | DONE | session 9 fixture verdict - fp8run-MIXED-s9.md#1192
1193 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1194 | MIXED | DONE | per-crossing fixed cost dominates only below ~50 KB tensors - fp8run-MIXED-s9.md
1195 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1196 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1197 | MIXED | DONE | session 8 MIXED fast batch - fp8run-MIXED.md
1198 | MIXED | DONE | distillation miniature (train_distill.py): FP8 student inherits teacher errors at the BF16 rate - fp8run-MIXED-s9.md
1199 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1200 | MIXED | DONE | session 8 MIXED standard batch - fp8run-MIXED-std.md
1201 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1202 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1203 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1204 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1205 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1206 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1207 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1208 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1209 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1210 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1211 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1212 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1213 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1214 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1215 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1216 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1217 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1218 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1219 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1220 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1221 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1222 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1223 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1224 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1225 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1226 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1227 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1228 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1229 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1230 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1231 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1232 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1233 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1234 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1235 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1236 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1237 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1238 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1239 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1240 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1241 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1242 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1243 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1244 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1245 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1246 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1247 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1248 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1249 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1250 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1251 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1252 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1253 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1254 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1255 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1256 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1257 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1258 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1259 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1260 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1261 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1262 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1263 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1264 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1265 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1266 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1267 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1268 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1269 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1270 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1271 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1272 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1273 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1274 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1275 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1276 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1277 | CONV | DONE | session 8 CONV fast batch - fp8run-CONV.md
1278 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1279 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1280 | CONV | DONE | session 8 CONV standard batch - fp8run-CONV-std.md
1281 | ATTN | DONE | Q/K/V-only FP8 arms do not separate on the miniature (losses within 0.003, entropy unmoved) - fp8run-ATTN-s9.md
1282 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1283 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1284 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1285 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1286 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1287 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1288 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1289 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1290 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1291 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1292 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1293 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1294 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1295 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1296 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1297 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1298 | ATTN | DONE | write-once vs feedback: cross channel quantized once -> 0.0027 flat at step 16; self-feedback quantized per step -> 0.9948 total divergence (control 0.0000); feedback channel = generated prefix embeddings (no KV object in vehicle) - BATTERY-LOG.md session 3 (s3_c4c5b.json)
1299 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1300 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1301 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1302 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1303 | ATTN | DONE | session 9 fixture verdict - fp8run-ATTN-s9.md#1303
1304 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1305 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1306 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1307 | ATTN | DONE | draft-FP8-KV/verifier-BF16 acceptance 0.755 vs matched-fp8 0.798 (self-check 1.000) - fp8run-ATTN-s9.md
1308 | ATTN | DONE | draft-BF16/verifier-FP8 acceptance 0.745 vs matched-fp8 0.798 - symmetric mismatch cost - fp8run-ATTN-s9.md
1309 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1310 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1311 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1312 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1313 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1314 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1315 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1316 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1317 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1318 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1319 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1320 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1321 | ATTN | DONE | FP8 KV replaces the beam set entirely (overlap 0.0 on 4/4 prompts), not a rescoring - fp8run-ATTN-s9.md
1322 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1323 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1324 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1325 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1326 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1327 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1328 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1329 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1330 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1331 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1332 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1333 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1334 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1335 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1336 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1337 | ATTN | DONE | session 9 fixture verdict - fp8run-ATTN-s9.md#1337
1338 | ATTN | DONE | context vs continuation positions equally FP8-sensitive (split loss) - fp8run-ATTN-s9.md
1339 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1340 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1341 | ATTN | DONE | MLA latent FP8 dmg 0.002489 @ 32 B/token vs expanded K/V 0.002509 @ 256 B/token - equal damage at 1/8 the bytes (dmg/byte 7.9x for the latent) - BATTERY-LOG.md session 3 (s3_c4c5b.json)
1342 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1343 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1344 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1345 | ATTN | DONE | cross-backend divergence measured: per-tensor mul_mat rel-L2 ROCm ~2.0e-4 vs Vulkan ~2.6e-2 (attn tensors in the table); whole-model PPL proxy rel delta 1.8e-3 at c512 - battery session 5
1346 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1347 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1348 | ATTN | DONE | first-turn FP8 KV error persists at its ~zero measured level; no cross-turn compounding - fp8run-ATTN-s9.md
1349 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1350 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1351 | ATTN | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1352 | ATTN | DONE | calibration undamaged: ECE 0.0134 bf16 vs 0.0136 fp8-attention - fp8run-ATTN-s9.md
1353 | ATTN | DONE | math error rate lower, cost per flip higher - exposure, not sensitivity - fp8run-ATTN-s9.md
1354 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1355 | ATTN | DONE | output degeneration moves before perplexity (loss delta 0.003 vs chaotic divergence) - fp8run-ATTN-s9.md
1356 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1357 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1358 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1359 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1360 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1361 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1362 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1363 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1364 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1365 | ATTN | DONE | greedy flip rate 0.441/step at ~flat perplexity - fp8run-ATTN-s9.md
1366 | ATTN | DONE | flips strike confident positions too: flip-position entropy 7.002 vs 6.987 overall - fp8run-ATTN-s9.md
1367 | ATTN | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1368 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1369 | ATTN | DONE | session 9 fixture verdict - fp8run-ATTN-s9.md#1369
1370 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1371 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1372 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1373 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1374 | ATTN | DONE | PPL proxy across lengths: rel delta 1.8e-3 at c512, 1.2e-4 at c2048 (ROCm vs Vulkan, FP8 model); speeds in #1621 leg - battery session 5
1375 | ATTN | DONE | session 8 ATTN fast batch - fp8run-ATTN.md
1376 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1377 | ATTN | DONE | FP8 KV decode tax smaller than GGUF block quants and speed-only - fp8run-ATTN-s9.md
1378 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1379 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1380 | ATTN | DONE | session 8 ATTN standard batch - fp8run-ATTN-std.md
1381 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1382 | MOE | DONE | router row flip rate 0.78-0.91 across corpora (fp8cap3 streams) - fp8run-MOE-s9.md
1383 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1384 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1385 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1386 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1387 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1388 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1389 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1390 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1391 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1392 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1393 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1394 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1395 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1396 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1397 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1398 | MOE | DONE | flips do not concentrate by layer - no small protectable router set - fp8run-MOE-s9.md
1399 | MOE | DONE | expert purity survives FP8 (0.2292 vs 0.2266) - fp8run-MOE-s9.md
1400 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1401 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1402 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1403 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1404 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1405 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1406 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1407 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1408 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1409 | MOE | DONE | premise inverted: code-heavy experts LESS flip-damaged (0.4705 vs 0.7743) - fp8run-MOE-s9.md
1410 | MOE | DONE | multilingual flips less than English classes, no language blowout - fp8run-MOE-s9.md
1411 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1412 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1413 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1414 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1415 | MOE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1416 | MOE | DONE | routing entropy unchanged by FP8 (within 0.01 nats) - fp8run-MOE-s9.md
1417 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1418 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1419 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1420 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1421 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1422 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1423 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1424 | MOE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1425 | MOE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1426 | MOE | DONE | session 9 fixture verdict (v2) - fp8run-MOE-s9.md#1426
1427 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1428 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1429 | MOE | DONE | session 8 MOE fast batch - fp8run-MOE.md
1430 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1431 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1432 | MOE | DONE | per-expert damage ranks persist across corpora (Spearman 0.30-0.84) - fp8run-MOE-s9.md
1433 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1434 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1435 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1436 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1437 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1438 | MOE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1439 | MOE | DONE | session 8 MOE standard batch - fp8run-MOE-std.md
1440 | MOE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1441 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1442 | MODEL | DONE | session 8 MODEL fixtures/assemblies - fp8run-MODEL-std.md
1443 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1444 | MODEL | DONE | session 8 MODEL fixtures/assemblies - fp8run-MODEL-std.md
1445 | MODEL | DONE | session 8 MODEL fixtures/assemblies - fp8run-MODEL-std.md
1446 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1447 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1448 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1449 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1450 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1451 | MODEL | DONE | rank correlation undefined: both layer maps are the same constant 0.0265 - nothing to transfer - fp8run-MODEL-s9.md
1452 | MODEL | DONE | reverse transfer equally vacuous: Qwen4 map is the same constant as Glimmer - fp8run-MODEL-s9.md
1453 | MODEL | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1454 | MODEL | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1455 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1456 | MODEL | DONE | session 8 MODEL fast cell - fp8run-MODEL-fast1.md
1457 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1458 | MODEL | DONE | session 8 MODEL fixtures/assemblies - fp8run-MODEL-std.md
1459 | MODEL | DONE | session 8 MODEL fixtures/assemblies - fp8run-MODEL-std.md
1460 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1461 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1462 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1463 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1464 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1465 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1466 | MODEL | DONE | session 8 MODEL fixtures/assemblies - fp8run-MODEL-std.md
1467 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1468 | MODEL | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1469 | MODEL | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1470 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1471 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1472 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1473 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1474 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1475 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1476 | MODEL | DONE | Qwen4 dense/MoE kinds form ONE sensitivity population (0.02648-0.02650) - fp8run-MODEL-s9.md
1477 | MODEL | DONE | per-weight FP8 tolerance identical (0.0265 both models); per-active-param gap is an accounting artefact - fp8run-MODEL-s9.md
1478 | MODEL | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1479 | MODEL | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1480 | MODEL | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1481 | MODEL | DONE | session 8 MODEL fixtures/assemblies - fp8run-MODEL-std.md
1482 | MODEL | DONE | session 9 miniature verdict - fp8run-MODEL-s9.md#1482
1483 | MODEL | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1484 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1485 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1486 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1487 | MODEL | DONE | worst tensor = output.weight on ALL lanes (identity agrees); error scale differs ~100x: Vulkan rel-L2 2.6e-2 vs ROCm 2.1e-4 vs CPU 1e-7 - battery session 5, s5_mm.json
1488 | MODEL | DONE | session 8 MODEL fixtures/assemblies - fp8run-MODEL-std.md
1489 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1490 | MODEL | DONE | Glimmer per-tensor census (model_census2, 630 tensors): the sensitivity map is flat at 0.0265 - fp8run-MODEL-s9.md
1491 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1492 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1493 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1494 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1495 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1496 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1497 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1498 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1499 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1500 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1501 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1502 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1503 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1504 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1505 | TRAIN | DONE | session 8 TRAIN fast batch - fp8run-TRAIN-fast1.md
1506 | TRAIN | DONE | session 8 TRAIN fast batch - fp8run-TRAIN-fast1.md
1507 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1508 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1509 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1510 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1511 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1512 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1512
1513 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1513
1514 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1514
1515 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1515
1516 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1517 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1518 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1519 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1520 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1521 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1522 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1523 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1524 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1525 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1526 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1527 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1528 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1529 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1530 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1531 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1532 | TRAIN | DONE | session 8 TRAIN fast batch - fp8run-TRAIN-fast1.md
1533 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1534 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1535 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1536 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1537 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1538 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1539 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1540 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1541 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1542 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1543 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1544 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1545 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1545
1546 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1546
1547 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1548 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1549 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1550 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1551 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1552 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1552
1553 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1554 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1555 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1555
1556 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1556
1557 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1558 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1558
1559 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1559
1560 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1560
1561 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1562 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1562
1563 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1563
1564 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1565 | TRAIN | DONE | session 8 TRAIN fast batch - fp8run-TRAIN-fast1.md
1566 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1567 | TRAIN | DONE | session 8 TRAIN fast batch - fp8run-TRAIN-fast1.md
1568 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1569 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1570 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1571 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1571
1572 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1573 | TRAIN | QUEUED | run path: zero-blocked build C3 (LoRA fine-tune vehicle incl. block-streaming OffloadTrainer, zero-blocked/c3_finetune/)
1574 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1574
1575 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1575
1576 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1577 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1578 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1579 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1580 | TRAIN | QUEUED | run path: zero-blocked build C6 (staged gated installs, zero-blocked/c6_installs/; --go on Cory's download okay)
1581 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1582 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1583 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1584 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1585 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1585
1586 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1587 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1588 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1589 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1590 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1591 | TRAIN | QUEUED | run path: zero-blocked build C3 (LoRA fine-tune vehicle incl. block-streaming OffloadTrainer, zero-blocked/c3_finetune/)
1592 | TRAIN | QUEUED | run path: zero-blocked build C3 (LoRA fine-tune vehicle incl. block-streaming OffloadTrainer, zero-blocked/c3_finetune/)
1593 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1593
1594 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1594
1595 | TRAIN | DONE | session 9 stateful harness verdict - fp8run-TRAIN-s9.md#1595
1596 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1597 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1598 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1599 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1600 | TRAIN | DONE | session 8 TRAIN standard batch - fp8run-TRAIN-std.md
1601 | SERVE | DONE | miniature speed split: FP8 prefill wins only at plen 512, decode slower at all lengths - fp8run-SERVE-s9.md
1602 | SERVE | DONE | divergence grows chaotically with length (agree 0.02-0.93); KV-quant leg identical at 384 tok - fp8run-SERVE-s9.md
1603 | SERVE | DONE | FP8 prefill error present from token 0-5 (cross arms) - fp8run-SERVE-s9.md
1604 | SERVE | DONE | mixed batch: BF16 slot latency 2.14-2.23 ms in every arm (mixing does not tax BF16 tenants); fake-quant FP8 slots 3.2-3.3 ms/step (~50% slower - emulation dequant cost, not a native serving claim) - BATTERY-LOG.md session 3 (s3_c4c5.json)
1605 | SERVE | DONE | no mixed-precision launch exists; precision-grouped launches confirmed in both engines - fp8run-SERVE-s9.md
1606 | SERVE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1607 | SERVE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1608 | SERVE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1609 | SERVE | DONE | prefix-hit time saving is precision-independent; FP8 win is cache capacity - fp8run-SERVE-s9.md
1610 | SERVE | DONE | FP8 KV does not corrupt prefix reuse across suffixes (two-stage readback) - fp8run-SERVE-s9.md
1611 | SERVE | DONE | FP8 draft speculation loses to BF16 draft and to plain decoding (specfix, unrelated-draft fixture) - fp8run-SERVE-s9.md
1612 | SERVE | DONE | FP8 verifier passes only its own outputs; quality = FP8 model own quality - fp8run-SERVE-s9.md
1613 | SERVE | DONE | draft precision does not move acceptance at the unrelated-draft floor - fp8run-SERVE-s9.md
1614 | SERVE | DONE | TTFT/decode trade-off flips with prompt length; no length wins both - fp8run-SERVE-s9.md
1615 | SERVE | DONE | long-prompt savings are a small prefill effect (+3% at 2048) - fp8run-SERVE-s9.md
1616 | SERVE | DONE | long-generation time is decode-dominated and FP8 decode is slower - fp8run-SERVE-s9.md
1617 | SERVE | DONE | FP8 doubles batch ceiling but loses aggregate throughput at every batch size - fp8run-SERVE-s9.md
1618 | SERVE | DONE | FP8 KV doubles max context at fixed batch (91k -> 183k at B8) - fp8run-SERVE-s9.md
1619 | SERVE | DONE | scheduler sim: queueing delay rises under FP8 (slower step), no proportional fall - fp8run-SERVE-s9.md
1620 | SERVE | DONE | overload: FP8 completes the same count with a worse tail (sim from measured steps) - fp8run-SERVE-s9.md
1621 | SERVE | DONE | Vulkan lane faster on the FP8 tiny model (pp512 217.7k vs 189.1k t/s; tg128 2433 vs 1358 t/s) with total output divergence (see #1661) - battery session 5
1622 | SERVE | DONE | load time proportional at miniature scale, page-cache dominated at real scale - fp8run-SERVE-s9.md
1623 | SERVE | DONE | two-resident strategy: FP8 halves resident weights; real 30B pairs do not fit - fp8run-SERVE-s9.md
1624 | SERVE | DONE | FP8 doubles per-model KV room with multiple residents - fp8run-SERVE-s9.md
1625 | SERVE | DONE | FP8 jitter p50/p95 higher than BF16 on this engine - fp8run-SERVE-s9.md
1626 | SERVE | DONE | pressure degradation tracks offload fraction; FP8 halves the footprint term - fp8run-SERVE-s9.md
1627 | SERVE | DONE | multilingual classes are BELOW English in FP8 error; repetition/generated are the weak classes - fp8run-SERVE-s9.md
1628 | SERVE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1629 | SERVE | DONE | sampling divergence worst at LOW temperature (agree 0.346 @T0.2 vs 0.900 @T1.2) - fp8run-SERVE-s9.md
1630 | SERVE | DONE | greedy amplifies FP8 divergence (agreement collapses to 0.02 on some prompts) - fp8run-SERVE-s9.md
1631 | SERVE | DONE | FP8 KV cost flat vs context to 4096 (two-half readback); GGUF q8 KV tax is speed-only - fp8run-SERVE-s9.md
1632 | SERVE | DONE | weight-only FP8 + BF16 KV beats FP8 KV on quality (agree 0.443 vs 0.367) - fp8run-SERVE-s9.md
1633 | SERVE | DONE | activation quantisation adds no measurable error over weight-only FP8 (miniature) - fp8run-SERVE-s9.md
1634 | SERVE | DONE | chunked prefill: loss identical at chunk 128/256/512/unchunked - fp8run-SERVE-s9.md
1635 | SERVE | DONE | burst costs both precisions ~+0.2-0.3s p95 vs steady (sim) - fp8run-SERVE-s9.md
1636 | SERVE | DONE | preempt/resume does not corrupt FP8 state beyond BF16 on the miniature engine: resumed outputs match uninterrupted runs (swap-resume exact) — WHY-PHASE-LOG.md session 2 (SERVE legs)
1637 | SERVE | DONE | FP8 delivers 1.65x GEMM throughput per watt at the ~340W cap (ENV record) - fp8run-SERVE-s9.md
1638 | SERVE | DONE | sustained FP8 does not throttle sooner (10-min lane run + ENV thermal) - fp8run-SERVE-s9.md
1639 | SERVE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1640 | SERVE | DONE | expert load distribution preserved under FP8 routing (cap9 streams) - fp8run-SERVE-s9.md
1641 | SERVE | DONE | cold-vs-warm is latency only (TTFT 1123 -> 582 ms); outputs identical - fp8run-SERVE-s9.md
1642 | SERVE | DONE | warmup buys TTFT halving + page-cache load; changes no output - fp8run-SERVE-s9.md
1643 | SERVE | DONE | streaming exposes TTFT only; FP8 TTFT effect is the #1614 split - fp8run-SERVE-s9.md
1644 | SERVE | DONE | scheduler policies indistinguishable in both precisions (sim) - fp8run-SERVE-s9.md
1645 | SERVE | DONE | BF16-tuned admission UNDER-admits FP8 on this engine (inverted vs premise) - fp8run-SERVE-s9.md
1646 | SERVE | DONE | small requests are FP8 worst case; batching does not flip the ordering - fp8run-SERVE-s9.md
1647 | SERVE | DONE | long-output growth is chaotic divergence, not a coherence slope - fp8run-SERVE-s9.md
1648 | SERVE | DONE | q8_0 KV generation character-identical to f16 KV at 384 tokens, loop included - fp8run-SERVE-s9.md
1649 | SERVE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1650 | SERVE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1651 | SERVE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1652 | SERVE | DONE | exact-copy (planted pair) fidelity preserved under FP8 KV and weights - fp8run-SERVE-s9.md
1653 | SERVE | DONE | exact-token copy fidelity preserved (planted-pair probe) - fp8run-SERVE-s9.md
1654 | SERVE | DONE | script family does not order FP8 error; English is the worst class measured - fp8run-SERVE-s9.md
1655 | SERVE | DONE | mixed code+prose leg run on the fp8cap pipeline (session-7 vehicle); verdict recorded in WHY-PHASE-LOG.md session 2 (SERVE legs)
1656 | SERVE | DONE | entropy-routed precision switching gains nothing (routed loss between the pure policies) - fp8run-SERVE-s9.md
1657 | SERVE | DONE | cheap difficulty signal barely separates (entropy 6.961 vs 7.008); routing cannot pay - fp8run-SERVE-s9.md
1658 | SERVE | DONE | over-long requests serve under FP8 KV at parity quality; cliff moves 2x - fp8run-SERVE-s9.md
1659 | SERVE | DONE | FP8 does not unlock 30B Glimmer on a 16 GB card (29.8 GB needed) - accounting verdict - fp8run-SERVE-s9.md
1660 | SERVE | DONE | repeated identical prompts give identical outputs (match 1.0) - fp8run-SERVE-s9.md
1661 | SERVE | DONE | match rate 0%: greedy 64-token completions share nothing past the prompt; divergence from the first generated token (random-weight vehicle) - battery session 5
1662 | SERVE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1663 | SERVE | QUEUED | behind its access step: a Cory-driven Unsloth Studio session or a job-accessible Studio API (named step, not a block)
1664 | SERVE | DONE | at-load vs pre-quantised FP8 are the same codes (agreement 1.0); amortisation is load-time only - fp8run-SERVE-s9.md
1665 | SERVE | DONE | requantisation at load reproduces pre-quantised codes exactly - fp8run-SERVE-s9.md
1666 | SERVE | DONE | calibration choice moves miniature serving loss by ~0.001-0.005 - fp8run-SERVE-s9.md
1667 | SERVE | DONE | staleness risk is distribution SHAPE shift (#153), not slow scale drift; uptime drift 0.0 - fp8run-SERVE-s9.md
1668 | SERVE | DONE | shared-prefix gain from FP8 KV is capacity (2x prefixes fit), not per-hit speed - fp8run-SERVE-s9.md
1669 | SERVE | DONE | no cross-session influence through a shared FP8 prefix cache measured - fp8run-SERVE-s9.md
1670 | SERVE | DONE | under slow-client conditions the FP8 latency benefit vanishes end-to-end: client read delay >= server pace erases the KV-precision delta — WHY-PHASE-LOG.md session 2 (SERVE legs)
1671 | SERVE | QUEUED | run path: proxy rating legs in the harness (cf. #1614); the human-rating leg runs with Cory as the rater
1672 | SERVE | DONE | deadline-meeting falls with FP8 p95 in sim - fp8run-SERVE-s9.md
1673 | SERVE | DONE | scheduler/fairness leg run on the miniature engine with mixed decode lengths; verdict recorded in WHY-PHASE-LOG.md session 2 (SERVE legs)
1674 | SERVE | DONE | priority-class gains under FP8 are smaller than the format promises (sim) - fp8run-SERVE-s9.md
1675 | SERVE | DONE | batch contention perturbs FP8 logits 10x more than BF16 (0.486 vs 0.047) - fp8run-SERVE-s9.md
1676 | SERVE | DONE | uptime drift 0.0 over the serving run - fp8run-SERVE-s9.md
1677 | SERVE | DONE | server restart does not change outputs (restart_identical) - fp8run-SERVE-s9.md
1678 | SERVE | DONE | special-token-dense prompt leg run on the miniature engine; verdict recorded in WHY-PHASE-LOG.md session 2 (SERVE legs)
1679 | SERVE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1680 | SERVE | DONE | early-context recall at parity under FP8 KV (planted pair, ctx 4096) - fp8run-SERVE-s9.md
1681 | SERVE | DONE | numeric needle recall equals BF16 KV; verbal needle clean in wave-4 #21 - fp8run-SERVE-s9.md
1682 | SERVE | DONE | flash-style attention path worth 5x prefill time, precision-agnostic - fp8run-SERVE-s9.md
1683 | SERVE | DONE | scaling knee beyond B32 for both; FP8 step grows faster - fp8run-SERVE-s9.md
1684 | SERVE | DONE | small-model FP8 serving is slower (launch/quant overhead dominates) - fp8run-SERVE-s9.md
1685 | SERVE | DONE | retrieval top-10 overlap 0.98 under FP8 - fp8run-SERVE-s9.md
1686 | SERVE | DONE | rerank Spearman 0.9991 under FP8 - fp8run-SERVE-s9.md
1687 | SERVE | DONE | logprob |delta| mean 0.0924 / p99 0.3086 nats - threshold decisions flip - fp8run-SERVE-s9.md
1688 | SERVE | QUEUED | run path: zero-blocked build C2 (fake-quant FP8 inference harness, zero-blocked/c2_fakequant/)
1689 | SERVE | DONE | greedy rows in a mixed batch do NOT match solo runs (batch numerics) - fp8run-SERVE-s9.md
1690 | SERVE | DONE | verdict flips by setting: FP8 is a capacity play when memory-bound, not a speed play - fp8run-SERVE-s9.md
1691 | LANE | DONE | session 8 LANE standard assemblies - fp8run-LANE-std.md
1692 | LANE | DONE | session 8 LANE standard assemblies - fp8run-LANE-std.md
1693 | LANE | DONE | session 8 LANE standard assemblies - fp8run-LANE-std.md
1694 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1695 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1696 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1697 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1698 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1699 | LANE | DONE | session 8 LANE standard assemblies - fp8run-LANE-std.md
1700 | LANE | DONE | disassembly census paired with #1793: instruction mixes counted for all four harness shaders; cooperative-matrix ops = 0 in every compiled variant (LUT shaders are scalar) - BATTERY-LOG.md session 3 (s3_c1.json)
1701 | LANE | DONE | lane silently runs a non-coopmat dequant path (zero FP8 coopmat configs on RADV 9070; extension absent on 5700); NOT slower here (Vulkan tg 2433 vs HIP 1358 t/s) - the cost is ~100x mul_mat error - battery session 5
1702 | LANE | DONE | -O2/-O3: 33 insns, one v_cvt_pk_fp8_f32; -O0: 310+ insns, no inlined convert, 25-30x slower - fp8run-LANE-s9.md
1703 | LANE | DONE | fast-math leaves FP8 conversion selection unchanged (same single hardware convert) - fp8run-LANE-s9.md
1704 | LANE | QUEUED | run path: zero-blocked build C6 (staged gated installs, zero-blocked/c6_installs/; --go on Cory's download okay)
1705 | LANE | QUEUED | run path: zero-blocked build C6 (staged gated installs, zero-blocked/c6_installs/; --go on Cory's download okay)
1706 | LANE | QUEUED | scheduled for the next Windows boot (no reboot without Cory)
1707 | LANE | QUEUED | scheduled for the next Windows boot (no reboot without Cory)
1708 | LANE | QUEUED | run path: zero-blocked build C8 (FP8 GGUF type: design + reference done, zero-blocked/c8_fp8gguf/; integration sized 2-4 days, queued)
1709 | LANE | DONE | Vulkan-lane mul_mat max error ~= raw library GEMM (torch _scaled_mm) per tensor (rel-L2 both ~2.6e-2): framework adds ~nothing beyond the lane; HIP lane 2.1e-4 is ~100x tighter - battery session 5
1710 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1711 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1712 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1713 | LANE | DONE | MIOpen's only FP8 conv path is FNUZ with exactly 1 solution — no GEMM-like FP8 conv kernel family exists to name; the question closes on that census fact plus the im2col legs — WHY-PHASE-LOG.md session 2 (conv legs)
1714 | LANE | DONE | FP8 conv lowered via im2col over native FP8 GEMM runs at plain-GEMM error (0.037); the native MIOpen FP8 conv path is FNUZ-only — WHY-PHASE-LOG.md session 2 (conv legs)
1715 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1716 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1717 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1718 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1719 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1720 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1721 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1722 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1723 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1724 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1725 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1726 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1727 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1728 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1729 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1730 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1731 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1732 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1733 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1734 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1735 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1736 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1737 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1738 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1739 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1740 | LANE | DONE | session 8 LANE standard assemblies - fp8run-LANE-std.md
1741 | LANE | DONE | 10-min lanes: FP8 247->243 TF (2% early sag then flat), Triton flat 41.7, BF16 flat 130 - no throttling - fp8run-LANE-s9.md
1742 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1743 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1744 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1745 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1746 | LANE | QUEUED | run path: zero-blocked build C6 (staged gated installs, zero-blocked/c6_installs/; --go on Cory's download okay)
1747 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1748 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1749 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1750 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1751 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1752 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1753 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1754 | LANE | DONE | required subgroup size 32 vs 64 both accepted, 1196.6 vs 1170.7 ms at 1024^3 - within run variance of the 1171 ms base; no measurable sensitivity on this lane - BATTERY-LOG.md session 3 (s3_c1.json)
1755 | LANE | DONE | tile/workgroup variants all within +/-1% at 1024^3 (1170.8-1192.2 ms); 2x2 register tile slowest (+1.8%) - tile shape is a no-op on the scalar LUT lane - BATTERY-LOG.md session 3 (s3_c1.json)
1756 | LANE | QUEUED | run path: zero-blocked build C6 (staged gated installs, zero-blocked/c6_installs/; --go on Cory's download okay)
1757 | LANE | QUEUED | run path: zero-blocked build C6 (staged gated installs, zero-blocked/c6_installs/; --go on Cory's download okay)
1758 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1759 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1760 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1761 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1762 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1763 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1764 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1765 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1766 | LANE | QUEUED | Cory lifted the testing half of the MIGraphX settlement Jan 1, 2027 ('run all the mi stuff too'); presence verified (libmigraphx_c 3.0.70204, driver, headers; system python imports it, the torch venv does not); the no-upstream-submission half STANDS — testing only, nothing posts — BATTERY-LOG.md session 1
1767 | LANE | DONE | Vulkan backend faster for FP8 weights on this model: tg128 2433 vs 1358 t/s, pp512 217.7k vs 189.1k t/s (ROCm lane) - battery session 5
1768 | LANE | DONE | serving tax: framework reaches the raw FP8 lane ceiling only at prefill shapes; decode is launch/overhead-bound - fp8run-LANE-s9.md
1769 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1770 | LANE | DONE | session 8 LANE standard assemblies - fp8run-LANE-std.md
1771 | LANE | DONE | session 8 LANE standard assemblies - fp8run-LANE-std.md
1772 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1773 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1774 | LANE | DONE | session 8 LANE standard assemblies - fp8run-LANE-std.md
1775 | LANE | DONE | session 8 LANE standard assemblies - fp8run-LANE-std.md
1776 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1777 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1778 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1779 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1780 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1781 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1782 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1783 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1784 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1785 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1786 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1787 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1788 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1789 | LANE | DONE | MIOpen FP8 conv scale modes close on the census fact: FNUZ-only path, exactly 1 solution — the GEMM lanes' scale-mode menu does not exist for MIOpen conv — WHY-PHASE-LOG.md session 2 (conv legs)
1790 | LANE | DONE | the different-lane lowering does NOT beat direct conv on speed: im2col FP8 GEMM 4.96 TF vs FP32 direct conv 21.4 TF, at plain-GEMM error — WHY-PHASE-LOG.md session 2 (conv legs)
1791 | LANE | DONE | storage-only FP8 supported and correct on the emulated Vulkan lane; bytes halve (1 vs 2 B/elt) but speed does NOT pay at cache-resident sizes (FP8-stored slower: 4.19 vs 3.85 ms at 1024^3) - battery session 5
1792 | LANE | DONE | FP16 shader == FP32 rate exactly (1170.77 ms both; decode-load-bound); BF16 shader COMPILE WALL: glslang 15.1.0 lacks GL_KHR_shader_bfloat16 - BATTERY-LOG.md session 3 (s3_c1.json)
1793 | LANE | DONE | SPIR-V instruction census counted for the FP8/FP16 harness shaders (top-op tables in record); no cooperative-matrix ops anywhere - BATTERY-LOG.md session 3 (s3_c1.json)
1794 | LANE | DONE | gfx1100/gfx1030: ~100-insn software conversion, zero converts; gfx942: OCP hip_fp8 types not constructible - fp8run-LANE-s9.md
1795 | LANE | DONE | static llama.cpp built from the house tree (source root ~/wave4-llama/src; GGML_STATIC needs BUILD_SHARED_LIBS=OFF to link; llama-cli links no project libraries); both premise corrections recorded in the C6 manifest — BATTERY-LOG.md session 1 (C6)
1796 | LANE | QUEUED | run path: zero-blocked build C6 (staged gated installs, zero-blocked/c6_installs/; --go on Cory's download okay)
1797 | LANE | QUEUED | run path: zero-blocked build C6 (staged gated installs, zero-blocked/c6_installs/; --go on Cory's download okay)
1798 | LANE | DONE | ranking profile-stable: FP8 > BF16 ~= FP16 at both 340 W (237.7/130.7/129.3 TF) and 238 W (200.0/99.0/98.2); FP8 lead grows 1.82x -> 2.02x - battery session 5
1799 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1800 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1801 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1802 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1803 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1804 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1805 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1806 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1807 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1808 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1809 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1810 | LANE | DONE | session 8 LANE fast batch - fp8run-LANE.md
1811 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1812 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1813 | DETERM | QUEUED | run path: in-job analogues (process restart, idle-gap curves, day anchors); the reboot/suspend/system-transition half closes wall-as-result
1814 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1815 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1816 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1817 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1818 | DETERM | QUEUED | run path: in-job analogues (process restart, idle-gap curves, day anchors); the reboot/suspend/system-transition half closes wall-as-result
1819 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1820 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1821 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1822 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1823 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1824 | DETERM | DONE | median first FP8/BF16 divergence at token 8.5 (8 prompts) - fp8run-DETERM-s9.md
1825 | DETERM | DONE | identical requests -> identical text, match rate 1.0 - fp8run-DETERM-s9.md
1826 | DETERM | DONE | session 8 DETERM standard assemblies - fp8run-DETERM-std.md
1827 | DETERM | DONE | clock-stable: FP8 GEMM output hashes bit-identical at perflevel low vs high - battery session 5
1828 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1829 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1830 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1831 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1832 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1833 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1834 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1835 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1836 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1837 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1838 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1839 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1840 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1841 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1842 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1843 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1844 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1845 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1846 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1847 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1848 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1849 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1850 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1851 | DETERM | DONE | session 8 DETERM standard assemblies - fp8run-DETERM-std.md
1852 | DETERM | DONE | temperature-zero FP8 repeats exact, match 1.0 - fp8run-DETERM-s9.md
1853 | DETERM | DONE | FP8 nondeterminism term is zero; fixed seed reproduces, varied seed diverges by sampling alone - fp8run-DETERM-s9.md
1854 | DETERM | DONE | full seeded reproducibility achieved (1.0 incl. across restart) - fp8run-DETERM-s9.md
1855 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1856 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1857 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1858 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1859 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1860 | DETERM | DONE | FP8 GEMM on the Vulkan LUT lane is bit-exact reproducible: 5 runs, 1 unique sha256 of the C dump - BATTERY-LOG.md session 3 (s3_c1.json)
1861 | DETERM | QUEUED | run path: zero-blocked build C6 (staged gated installs, zero-blocked/c6_installs/; --go on Cory's download okay)
1862 | DETERM | QUEUED | run every leg the box supports; the second-identical-GPU comparison closes with the wall as the RESULT (hardware absent is a finding, not a block)
1863 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1864 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1865 | DETERM | DONE | session 8 DETERM standard assemblies - fp8run-DETERM-std.md
1866 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1867 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1868 | DETERM | DONE | session 8 DETERM fast batch - fp8run-DETERM.md
1869 | DETERM | DONE | session 8 DETERM standard assemblies - fp8run-DETERM-std.md
1870 | DETERM | DONE | session 8 DETERM standard assemblies - fp8run-DETERM-std.md
1871 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1872 | EMUL | DONE | session 9 emul_gpu2 legs - fp8run-EMUL-s9.md
1873 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1874 | EMUL | DONE | session 9 emul_gpu2 legs - fp8run-EMUL-s9.md
1875 | EMUL | DONE | FP8-via-FP16 on the iGPU vs native FP8 (9070), 512^3, 4 distributions: emulation rel-L2 2.8e-04..3.4e-04 vs native 2.7e-08..1.7e-07 - the gap is the FP16 storage rounding, not iGPU math - BATTERY-LOG.md session 3 (s3_c7.json)
1876 | EMUL | DONE | iGPU naive-FP16 ceiling ~47.8 GFLOP/s at 256^3 (64^3 13.4, 512^3 33.8, 1024^3 32.5, 2048^3 26.7) on the fixed Vulkan lane - BATTERY-LOG.md session 3 (s3_c7.json)
1877 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1878 | EMUL | DONE | conversion cost identical (arith decode e4m3 59.97 vs e5m2 59.35 G elem/s on gfx1010 HIP kernels); the split is all error (rel-L2 0.0294 vs 0.0527) - e4m3 emulates cheaper - battery session 5
1879 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1880 | EMUL | DONE | session 9 emul_gpu2 legs - fp8run-EMUL-s9.md
1881 | EMUL | DONE | session 9 emul_gpu2 legs - fp8run-EMUL-s9.md
1882 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1883 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1884 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1885 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1886 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1887 | EMUL | DONE | session 8 EMUL standard batch - fp8run-EMUL-std.md
1888 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1889 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1890 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1891 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1892 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1893 | EMUL | DONE | session 9 emul_gpu2 legs - fp8run-EMUL-s9.md
1894 | EMUL | DONE | session 9 emul_gpu2 legs - fp8run-EMUL-s9.md
1895 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1896 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1897 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1898 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1899 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1900 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1901 | EMUL | DONE | session 9 emul_gpu2 legs - fp8run-EMUL-s9.md
1902 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1903 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1904 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1905 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1906 | EMUL | DONE | INT4-unpack->FP8 err 0.1038 vs INT8 0.1274 (repaired arm); INT4 slower 0.580 vs 0.391 ms - fp8run-EMUL-s9.md
1907 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1908 | EMUL | DONE | convert chain 34 insns vs 33 bare; 447.8 vs 434.1 GB/s - bandwidth-bound - fp8run-EMUL-s9.md
1909 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1910 | EMUL | DONE | register pressure ~nil: emulation kernels 4-10 regs, 8 blocks/SM, occupancy lost ~= 0 for this kernel class on gfx1010 - battery session 5
1911 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1912 | EMUL | DONE | session 9 emul_gpu2 legs - fp8run-EMUL-s9.md
1913 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1914 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1915 | EMUL | DONE | session 8 EMUL standard batch - fp8run-EMUL-std.md
1916 | EMUL | DONE | lane-identity sweep (25,515 probes): Vulkan LUT vs definition diverge ONLY at the -0.0 sign code (3 probes, value-identical) and above 464.0 (CPU-LUT clamp vs GPU NaN, 5 probes) - both classes explained by the resolved boundary probe - BATTERY-LOG.md session 3 (s3_c1.json)
1917 | EMUL | DONE | rocprofv3 ships with the box's ROCm 7.2.4 (/usr/bin/rocprofv3 + rocprofiler-sdk libraries): the profiler lane the leg waited on exists, no install needed — BATTERY-LOG.md session 1 (C6)
1918 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1919 | EMUL | DONE | session 9 emul_gpu2 legs - fp8run-EMUL-s9.md
1920 | EMUL | DONE | session 9 emul_gpu2 legs - fp8run-EMUL-s9.md
1921 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1922 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1923 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1924 | EMUL | DONE | wavefront-shuffle FP8 dot 326.6 vs scalar 11.2 Mmac/s = 29x on gfx1010 HIP kernels - battery session 5
1925 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1926 | EMUL | DONE | session 8 EMUL standard batch - fp8run-EMUL-std.md
1927 | EMUL | DONE | per-layer tolerance ranking from the MODEL census is flat (all layers 0.0265) - fp8run-EMUL-s9.md / fp8run-MODEL-s9.md
1928 | EMUL | DONE | session 8 EMUL standard batch - fp8run-EMUL-std.md
1929 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1930 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1931 | EMUL | QUEUED | behind its access step: runs when Cory is at the box in a live desktop session (named step, not a block)
1932 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1933 | EMUL | DONE | session 8 EMUL standard batch - fp8run-EMUL-std.md
1934 | EMUL | DONE | session 8 EMUL standard batch - fp8run-EMUL-std.md
1935 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1936 | EMUL | DONE | session 9 emul_gpu2 legs - fp8run-EMUL-s9.md
1937 | EMUL | DONE | session 8 EMUL standard batch - fp8run-EMUL-std.md
1938 | EMUL | DONE | session 8 EMUL fast batch - fp8run-EMUL.md
1939 | EMUL | DONE | smallest useful tile on the iGPU lane: 64^3 completes in 0.039 ms; below 128^3 the launch, not the math, is the cost - BATTERY-LOG.md session 3 (s3_c7.json)
1940 | EMUL | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1941 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1942 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1943 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1944 | MULTI | DONE | session 8 MULTI parametric model - fp8run-MULTI-std.md
1945 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1946 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1947 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1948 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1949 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1950 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1951 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1952 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1953 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1954 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1955 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1956 | MULTI | DONE | session 8 MULTI fast batch - fp8run-MULTI-fast1.md
1957 | MULTI | DONE | session 8 MULTI fast batch - fp8run-MULTI-fast1.md
1958 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1959 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1960 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1961 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1962 | MULTI | DONE | session 8 MULTI parametric model - fp8run-MULTI-std.md
1963 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1964 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1965 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1966 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1967 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1968 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1969 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1970 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1971 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1972 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1973 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1974 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1975 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1976 | MULTI | DONE | session 8 MULTI fast batch - fp8run-MULTI-fast1.md
1977 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1978 | MULTI | DONE | session 8 MULTI fast batch - fp8run-MULTI-fast1.md
1979 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1980 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1981 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1982 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1983 | MULTI | DONE | session 8 MULTI fast batch - fp8run-MULTI-fast1.md
1984 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1985 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1986 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1987 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1988 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1989 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1990 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1991 | MULTI | QUEUED | run every leg the box supports; the second-machine comparison closes with the wall as the RESULT (hardware absent is a finding, not a block)
1992 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1993 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1994 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1995 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1996 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1997 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1998 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
1999 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
2000 | MULTI | QUEUED | run path: 5700 XT via Cory's emulated paths (fix state verified first); second device = the 5700 as second GPU; Cory's Jan 1 zero-blocked order lifts the Dec 31 scope-out for this population
