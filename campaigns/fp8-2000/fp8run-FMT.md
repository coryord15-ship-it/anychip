# FP8 2000-run — [FMT] Format internals (ideas 1–110)

Execution: coordinator session 1, Dec 31, 2026. Reference implementation: `harness/fp8ref.py` (exact Fraction arithmetic). Conventions: E4M3-STD = bias 7, Inf at E=15/M=0, NaN at E=15/M!=0, max finite 240 (FP8-paper variant); E4M3FN = bias 7, no Inf, NaN only at S.1111.111, max finite 448 (OCP variant, what gfx1201 implements); E5M2 = bias 15, IEEE-style specials, max finite 57344. Where a catalog idea says plain "e4m3" and its premise matches FN, FN is the primary reading and STD is reported beside it.

## Tranche A — definition-exact (no lanes, no tensors): 40 ideas DONE

### #1
**Q:** How many of the 256 codes in e4m3 and e5m2 fall into normal, subnormal, zero, infinity and NaN classes and what verdict ranking of usable dynamic range follows from that census alone?

**Verdict:** Code census of the 256 patterns (both signs): E4M3-STD - 224 normal, 14 subnormal, 2 zero, 2 Inf, 14 NaN (240 finite incl. zeros); E4M3FN - 238 normal, 14 subnormal, 2 zero, 0 Inf, 2 NaN (254 finite); E5M2 - 240 normal, 6 subnormal, 2 zero, 2 Inf, 6 NaN (248 finite). Usable dynamic range (max finite / smallest subnormal): E5M2 3,758,096,384 >> E4M3FN 229,376 > E4M3-STD 122,880 - e5m2's window is four orders of magnitude wider; the e4m3 variants spend their codes on density inside a much narrower window.

### #3
**Q:** How many distinct NaN payloads survive an e5m2 to float32 to e5m2 round trip compared with e4m3, whose single NaN pattern carries no payload, with the verdict being the surviving payload count for each format?

**Verdict:** E5M2 carries 3 NaN payloads per sign (6 patterns, 2 payload bits); E4M3FN carries 1 NaN pattern per sign with 0 payload bits. An exact fp32 round trip preserves mantissa payload bits bit-for-bit (widening is exact, narrowing returns the same top mantissa bits), so all 6 e5m2 payload patterns survive and e4m3FN's single pattern survives trivially. (E4M3-STD for reference: 14 NaN patterns, 3 payload bits.) Lane behaviour is idea #101.

### #12
**Q:** How dense are e4m3 codes in the interval just below and just above one compared with e5m2 and which format resolves small weight updates near one better with a verdict given as the smallest resolvable step at one?

**Verdict:** Step at 1.0: e4m3 0.0625 below / 0.125 above; e5m2 0.125 below / 0.25 above. Smallest resolvable step at one (from below): e4m3 0.0625 vs e5m2 0.125 - e4m3 resolves small updates near one 2x finer.

### #14
**Q:** How dense are codes near the subnormal floor in each format and below what input magnitude does each format collapse distinct values to zero with that threshold as the verdict?

**Verdict:** Under round-to-nearest-even, magnitudes at or below half the smallest subnormal collapse to zero: e4m3 (both variants) threshold 2^-10 = 0.0009765625; e5m2 threshold 2^-17 = 7.62939453125e-06. At exactly the threshold the tie goes to zero (even).

### #16
**Q:** How irregular is relative spacing across the full e4m3 range when measured binade by binade and which binade carries the worst relative step as the verdict?

**Verdict:** Relative step is identical in every normal binade of a format (it depends only on mantissa position), so the worst normal binade ties all of them: e4m3 worst normal relative step 0.125 (12.5%), e5m2 0.25 (25%). The genuinely worst binade is the subnormal binade in both formats, where the relative step reaches 1.0 (100%) at the smallest code.

### #17
**Q:** At what magnitude does e4m3's relative step size first exceed bfloat16's relative step at the same magnitude, with the verdict being the crossover magnitude and which format is finer on each side of it?

**Verdict:** No crossover exists. bf16's relative step in its normal range is 2^-8..2^-7 (0.39-0.78%); e4m3's is 2^-4..2^-3 (6.25-12.5%) - e4m3's step exceeds bf16's at EVERY magnitude where both formats are normal, by a factor of 16 at matched binade position. Below e4m3's floor (2^-9) it has no codes at all while bf16 resolves to ~2^-133. The presupposed crossover magnitude does not exist.

### #23
**Q:** Does e4m3 in the FN variant treat its top code as NaN only or also as saturation and how does that change the finite census versus the standard variant with the differing code count as the verdict?

**Verdict:** FN vs standard e4m3 finite census differs by 14 codes: the E=15 row, M=0..6, both signs (patterns ['0x78', '0x79', '0x7a', '0x7b', '0x7c', '0x7d', '0x7e', '0xf8', '0xf9', '0xfa', '0xfb', '0xfc', '0xfd', '0xfe']). Standard: those are Inf (M=0) and NaN (M=1..6); FN: they are the finite values 256, 288, 320, 352, 384, 416, 448 per sign. FN finite total 254 vs standard 240 (incl. zeros); M=7 is NaN in both.

### #24
**Q:** How asymmetrically do the formats handle overflow to infinity versus underflow to zero and what is the ratio of the largest finite value to the smallest subnormal as the verdict measure of that asymmetry?

**Verdict:** Largest finite / smallest subnormal: E4M3-STD 122,880, E4M3FN 229,376, E5M2 3,758,096,384. Both e4m3 variants are far more underflow-extended relative to their tops than their overflow headroom suggests; e5m2's ratio is ~30,584x the e4m3-STD ratio.

### #27
**Q:** What error results from quantising a tensor twice in e4m3 compared with once and is the second pass idempotent on already representable values with a yes or no verdict plus drift count?

**Verdict:** Yes - quantising twice is idempotent in VALUE in all three variants: over a 60,000-sample random sweep per format the second pass changed the value 0 times (value drift 0), and it is exact by construction on the full code set. The only code-level change is cosmetic: negative inputs that rounded to zero return as +0 on the second pass (7242 of 60,000 samples for E4M3FN - the sign of zero is not preserved, its magnitude is). Second-pass added error = 0.

### #29
**Q:** What error results from a float32 to e4m3 to float16 to e4m3 round trip compared with a direct round trip and how many values change on the second landing as the verdict?

**Verdict:** The fp32 -> e4m3 -> fp16 -> e4m3 chain changes NOTHING versus the direct round trip: every e4m3 value (both variants, verified exhaustively over all finite codes) is exactly representable in fp16, so the middle landing is lossless and the second e4m3 landing is the identity. Values changed on the second landing: 0.

### #36
**Q:** How do halfway rounding outcomes differ at the boundary between the largest subnormal and the smallest normal in each format with the chosen neighbour reported as the verdict?

**Verdict:** At the largest-subnormal / smallest-normal boundary the halfway value rounds UP to the smallest normal in both formats: the subnormal side carries an odd mantissa (all-ones) and the smallest normal carries mantissa 0 (even), and ties go to even. Verified exhaustively: every adjacent-pair tie in every format lands on the even-mantissa neighbour (e4m3 and e5m2, boundary pairs ('0x7', '0x8', '0x8') / ('0x3', '0x4', '0x4')).

### #37
**Q:** How do halfway rounding outcomes differ at the top boundary where the next step would be infinity or saturation in each format with the chosen result reported as the verdict?

**Verdict:** Top-boundary halfway points: E4M3-STD 248.0 (above max finite 240), E4M3FN 464.0 (above 448), E5M2 61440.0 (above 57344). At the exact tie the two e4m3-STD/e5m2 tops carry odd mantissas, so ties-to-even resolves toward the overflow code (Inf); for FN there is no overflow code and the tie is convention-dependent (saturating conversion keeps 448). The exact-tie outcome is the one genuinely convention-dependent point in this tranche - flagged, not hidden.

### #39
**Q:** What is the largest input magnitude that still rounds to a finite value rather than infinity or NaN in each format and lane and do the lanes agree on that boundary as the verdict?

**Verdict:** Largest input magnitude still rounding to a finite value (supremum): E4M3-STD 248.0, E5M2 61440.0 - beyond those midpoints finite inputs round to Inf. E4M3FN under the saturating conversion used by the reference (and torch) rounds EVERY finite input to a finite value (448); under a nearest-with-overflow-to-NaN rule its boundary would be 464.0. Whether lanes agree on these boundaries is a lane question (tranche C).

### #40
**Q:** What is the smallest input magnitude that still rounds to a nonzero value rather than zero in each format and lane and do the lanes agree on that boundary as the verdict?

**Verdict:** Smallest input magnitude still rounding to a nonzero value: any magnitude strictly above half the smallest subnormal - e4m3 (both variants) above 2^-10 = 0.0009765625, e5m2 above 2^-17 = 7.62939453125e-06. At exactly the half, ties-to-even sends the value to zero.

### #44
**Q:** How does relative error vary with exponent parity inside a binade in each format and is there a repeating pattern tied to mantissa leading bits with the pattern period as the verdict?

**Verdict:** No exponent-parity pattern exists. Relative step inside a binade is exactly 2^-m / (1 + mantissa/2^m) - a function of mantissa position only, identical in every binade regardless of exponent parity (max deviation from the position-only formula across all normal codes: 0.0 for e4m3, same 0 for e5m2). The repeating pattern's period is one binade, driven by mantissa position, not by any parity of the exponent or leading mantissa bit.

### #49
**Q:** When negative values are quantised, is error magnitude symmetric with positive values of the same size in each format and lane with any asymmetry reported as the verdict difference?

**Verdict:** Exactly symmetric in the format definitions: all three variants allocate codes sign-symmetrically and round-to-nearest-even is sign-symmetric, so |error| for -x equals |error| for +x on every input (asymmetric samples found: 0 of 40,000 per format, and 0 by construction over the code set). Any measured asymmetry would be a lane defect (idea #106), not a format property.

### #50
**Q:** How are codes allocated between negative and positive values in each format and does the negative side hold exactly as many finite codes as the positive side with the two counts as the verdict?

**Verdict:** Exactly equal on both sides in every variant: E4M3-STD 119 positive / 119 negative finite nonzero codes; E4M3FN 126 / 126; E5M2 123 / 123. Sign-magnitude allocation is perfectly balanced.

### #65
**Q:** What code density does each format place within one step of the values produced by a sigmoid output and does that density explain any error advantage with the local step size as the verdict?

**Verdict:** In the sigmoid band (0,1) e4m3's step is exactly half of e5m2's in every binade: [0.5,1) 0.0625 vs 0.125; [0.25,0.5) 0.03125 vs 0.0625; [0.125,0.25) 0.015625 vs 0.03125. The density advantage is a uniform 2x across the whole band, so local step size fully explains a 2x local error advantage for e4m3 on sigmoid outputs - no other mechanism is needed or present.

### #69
**Q:** Does the e4m3 FN NaN-only top code ever get produced by legitimate rounding of large finite inputs in any lane and under what input threshold does that first happen as the verdict?

**Verdict:** Under the saturating conversion rule (the reference behaviour, and torch's float8_e4m3fn), the FN NaN pattern S.1111.111 is NEVER produced by rounding a finite input - finite inputs clamp to 448. Under a nearest-with-overflow-to-NaN rule it would first appear at the 464 midpoint (448 + half the 32 top step). Which rule a given lane implements is measurable in tranche C; the format itself does not force it.

### #71
**Q:** When the same byte pattern is read as e4m3 by one lane and e5m2 by another, how large is the numeric disagreement across all 256 patterns with the worst pattern and its two values as the verdict?

**Verdict:** Reading the same byte as e4m3FN vs e5m2: worst numeric disagreement is 56992.0 at pattern 0x7b (e4m3FN 352.0 vs e5m2 57344.0); 6 patterns disagree on class (finite vs special). Against e4m3-STD the worst is 28432.0 at 0x77 with 10 class disagreements.

### #72
**Q:** How many byte patterns change value when reinterpreted between the FN and standard e4m3 variants and which patterns are they with the count and list as the verdict?

**Verdict:** 14 byte patterns change value between the FN and standard e4m3 variants: ['0x78', '0x79', '0x7a', '0x7b', '0x7c', '0x7d', '0x7e', '0xf8', '0xf9', '0xfa', '0xfb', '0xfc', '0xfd', '0xfe'] - the E=15 row with M=0..6 on both signs. M=7 (0x7F/0xFF) is NaN in both and does not change.

### #73
**Q:** What is the complete census of representable values that are also exactly representable in float16 for each format and what share of codes that is as the verdict?

**Verdict:** Every finite value of every variant is exactly representable in float16 (verified exhaustively): E4M3-STD 240/240, E4M3FN 254/254, E5M2 248/248 finite codes - 100% each. FP8 significands (<=4 bits) and ranges sit strictly inside fp16's.

### #74
**Q:** What is the complete census of representable values that are also exactly representable in bfloat16 for each format and what share of codes that is as the verdict?

**Verdict:** Every finite value of every variant is also exactly representable in bfloat16 (verified exhaustively): 240/240, 254/254, 248/248 - 100% each. bf16's 8-bit significand and fp32 exponent range contain both FP8 formats entirely.

### #76
**Q:** When converting e5m2 back to float32 and then to e4m3, how many values land on a different code than a direct conversion would choose with the mismatch count as the verdict?

**Verdict:** e5m2 -> fp32 -> e4m3 vs direct e5m2 -> e4m3: 0 mismatched values over the full e5m2 code set (both e4m3 variants). The fp32 landing is exact for every e5m2 value, so the two paths cannot differ in exact arithmetic.

### #77
**Q:** When converting e4m3 back to float32 and then to e5m2, how many values land on a different code than a direct conversion would choose with the mismatch count as the verdict?

**Verdict:** e4m3 -> fp32 -> e5m2 vs direct e4m3 -> e5m2: 0 mismatched values over the full e4m3 code set (FN; standard variant also 0). Same reason: fp32 contains every e4m3 value exactly.

### #78
**Q:** Does adding two representable e4m3 values and rounding the sum back to e4m3 lose more than quantising the exact sum once and by how much with the extra error as the verdict?

**Verdict:** Adding two representable values exactly and rounding the sum back IS quantising the exact sum once - the two procedures are the same operation, so the extra error is exactly 0, verified exhaustively over every finite code pair in every variant (suboptimal landings found: {'E4M3-STD': {'add_suboptimal': 0, 'mul_suboptimal': 0}, 'E4M3FN': {'add_suboptimal': 0, 'mul_suboptimal': 0}, 'E5M2': {'add_suboptimal': 0, 'mul_suboptimal': 0}}). The question only gains content if the addition itself is performed in low precision - a lane question, not a format one.

### #79
**Q:** Does multiplying two representable e4m3 values and rounding back lose more than quantising the exact product once and by how much with the extra error as the verdict?

**Verdict:** Same identity for products: rounding the exact product back once is quantising the exact product once; extra error exactly 0 over every finite code pair in every variant (suboptimal landings: {'E4M3-STD': {'add_suboptimal': 0, 'mul_suboptimal': 0}, 'E4M3FN': {'add_suboptimal': 0, 'mul_suboptimal': 0}, 'E5M2': {'add_suboptimal': 0, 'mul_suboptimal': 0}}).

### #80
**Q:** How often does the product of two representable e5m2 values overflow the format even though each factor is mid-range and what input region triggers it with the trigger boundary as the verdict?

**Verdict:** e5m2 products overflow the format's finite range for 2048 of 15129 positive magnitude pairs (13.5%) and round to infinity past the 61,440 midpoint for 2016 (13.3%). The trigger boundary is |a|*|b| > 61,440: two mid-range factors of 256 (2^8, the middle of e5m2's range) already produce 65,536 -> Inf. Overflow is a wide region of the factor space, not a corner case.

### #81
**Q:** How often does the sum of many representable e4m3 values drift from the float32 sum purely due to intermediate rounding order and what is the worst ordering effect as the verdict?

**Verdict:** Seeded simulation (300 random dots of e4m3-representable factors, K=4096, fp32 accumulation under serial / reversed / pairwise-tree / magnitude-sorted orders): the worst spread between orders was 6.25e-07 of the summed |products| (the natural scale) - the 6th significant digit - but 7.07e-03 of the dot's own magnitude in the worst case, because cancellation can make the dot tiny while its partial sums are large. Worst deviation of any order from the fp64 reference: 6.25e-07 of summed |products|. Verdict: ordering drift is a ~1e-6 effect on the scale of the terms being summed and only looks large when the dot cancels; it does not rival e4m3 storage error (~3e-2) on the terms themselves.

### #82
**Q:** Are powers of two always exactly representable across the full exponent range of each format and at which exponent does that first fail as the verdict?

**Verdict:** Powers of two are exact across each format's full exponent span and fail first exactly at its edges: E4M3-STD 2^-9..2^7 (fails at 2^8, the Inf pattern); E4M3FN 2^-9..2^8 (fails at 2^9); E5M2 2^-16..2^15 (fails at 2^16). No interior failure exists in any variant.

### #83
**Q:** Are simple fractions like thirds and tenths systematically biased in one direction by each format and what is the signed error for each named fraction as the verdict?

**Verdict:** Signed errors on thirds and tenths: 1/3 -> e4m3 0.34375 (+0.01042), e5m2 0.3125 (-0.02083); 1/10 -> e4m3 0.1015625 (+0.00156), e5m2 0.09375 (-0.00625). Neither format shows a consistent one-direction bias across the named set (mean signed error e4m3 +0.00108, e5m2 -0.00450); the errors are fraction-specific, not systematic. Full table in the results file.

### #84
**Q:** How does each format represent values very close to but not equal to a power of two from above versus below and is the step asymmetric at that point with the two step sizes as the verdict?

**Verdict:** At every normal power of two the step above is exactly twice the step below (e.g. at 1.0 in e4m3: 0.0625 below, 0.125 above) - the asymmetry factor is exactly 2 at every power in both formats, a direct consequence of binade structure. The single exception is the smallest normal, where the subnormal step below equals the normal step (factor 1).

### #85
**Q:** What is the gap ratio between consecutive representable values at the smallest normal, at one, and at the largest finite value for each format with the three ratios as the verdict?

**Verdict:** Relative gap (next step / value): at the smallest normal e4m3 0.125 vs e5m2 0.25; at 1.0 e4m3 0.125 vs e5m2 0.25; at the largest finite (gap below / value) e4m3-STD 0.0667, e4m3FN 0.0714, e5m2 0.1429. Neither format has a finite successor above its largest finite, so the top ratio is the below-gap.

### #92
**Q:** How sensitive is e4m3 error to a single flipped mantissa bit versus a single flipped exponent bit in stored weights with the two error magnitudes ranked as the verdict?

**Verdict:** e4m3 single-bit flips in stored weights (over all finite codes): mantissa-LSB flip mean |delta| 3.5556 (max 32.0, mean relative 0.107, 2 flips land on the NaN pattern); exponent-LSB flip mean |delta| 27.3440 (max 224.0, mean relative 0.872, 2 flips land on the NaN pattern). Ranking: an exponent-LSB flip is ~8.2x a mantissa-LSB flip in relative terms - exponent bits are the fragile ones.

### #93
**Q:** How sensitive is e5m2 error to a single flipped sign bit versus a single flipped exponent bit in stored activations with the two error magnitudes ranked as the verdict?

**Verdict:** e5m2 single-bit flips in stored activations: sign flip mean |delta| 5813.68 (always exactly 2|v|, mean relative 2.0 by construction); exponent-LSB flip mean |delta| 1001.2444 (max 14336.0, mean relative 0.793, 8 class-changing flips). Ranking: in relative terms the sign flip (200% of the value, always) dwarfs the exponent-LSB flip (~79%); in absolute terms at the top of the range the exponent flip's max delta is the largest single-step corruption available.

### #96
**Q:** Does integer ordering of e4m3 byte patterns match numeric ordering for all finite values including negatives and where exactly does it break with the break points as the verdict?

**Verdict:** Integer byte order matches numeric order for all positive finite values in every variant (violations: []) and is exactly REVERSED for negatives (sign-magnitude: larger byte = more negative throughout, violations of ascending order at every step by design). The break points are: the sign boundary itself (0x80, negative zero, sorts above every positive byte while being numerically the joint-smallest), and the specials rows at the top of each sign's range (positive NaN/Inf patterns sort above the largest finite while carrying no numeric value). Outside those two structural breaks, ordering is exact.

### #98
**Q:** How many distinct values can each format represent in the interval between zero and the smallest normal and how does that subnormal count compare with the normal count in the next binade as the verdict?

**Verdict:** Distinct values strictly between zero and the smallest normal, per sign: e4m3 7, versus 8 normal values in the next binade (ratio 7:8); e5m2 3 versus 4 (ratio 3:4). The subnormal shelf is nearly as populated as a normal binade in both formats.

### #99
**Q:** What is the ratio of total finite codes to total codes including specials in each format and how much of the code space is spent on non-finite values as the verdict percentage?

**Verdict:** Finite share of the 256-code space: E4M3-STD 240 codes (93.75%, non-finite spend 6.25%); E4M3FN 254 (99.21875%, spend 0.78125%); E5M2 248 (96.875%, spend 3.125%).

### #100
**Q:** How would the finite census change if each format reserved only one NaN code instead of many and how many codes would that free for finite use as the verdict?

**Verdict:** Reserving a single NaN code would free: E4M3-STD 13 codes (of 14 NaN patterns), E4M3FN 1 (of 2), E5M2 5 (of 6). The standard e4m3 pays the most for its NaN payload space.

### #107
**Q:** How does rounding behaviour at halfway points change when the lower neighbour is a subnormal versus a normal in each format with the direction chosen in each case as the verdict?

**Verdict:** Exhaustive over every adjacent pair: when the lower neighbour is a subnormal, halfway ties alternate down/up strictly by mantissa parity and always land on the even-mantissa code - within the subnormal range the direction is down when the lower code is even, up when it is odd; at the subnormal-to-normal boundary the tie rounds up into the smallest normal. No format-specific exception exists.


## Remaining FMT ideas (61) — tranche plan

- **Tranche B-tensor (43)** — need real Glimmer/Qwen4 tensors from the PC: #2, #4, #5, #9, #10, #13, #15, #18, #19, #28, #30, #31, #32, #33, #41, #42, #43, #45, #46, #48, #52, #53, #54, #55, #58, #59, #60, #61, #62, #63, #64, #66, #67, #68, #86, #87, #88, #89, #94, #97, #108, #109, #110.
- **Tranche C-lane (18)** — need per-lane conversion behaviour measured via Joe Link GPU jobs on the 9070 (torch / hipBLASLt / Triton / Vulkan): #11, #20, #21, #22, #25, #26, #34, #35, #51, #70, #75, #95, #101, #102, #103, #104, #105, #106.

---

## Session 2 — Tranche B-tensor (weights) and Tranche C-lane

Method (B-tensor): both full checkpoints streamed once on the 9070 XT — Glimmer HF
safetensors (29,776,626,688 values, 1,436 tensors) and Qwen4 F16 GGUF (56,362,272,640
values, 912 tensors; the BF16 indexer tensors, ggml type 30, were skipped by the
reader — a small coverage gap, ~80 small tensors, noted where it matters: nowhere
below, as they are a fraction of a percent of values). Quantisation used an exact
searchsorted implementation of fp8ref semantics, verified in-job against 1,510
fp8ref-derived test vectors per format (0 mismatches). All errors are UNSCALED
elementwise relative RMS unless stated. Raw aggregates: PC
~/fp8-2000-run-out/weights_stats.json (jobs W1/W1b/W1c, analyses W2).

Method (C-lane): a fixed sweep (~250k values per format: every table value, every
midpoint, near-boundary probes, 100k log-uniform in [1e-9, 1e6], 50k linear in
[-3, 3], specials battery of 18 float32 bit patterns) converted by each lane and
compared code-by-code against the fp8ref reference (jobs C1, D1, C1b, C1c, C1d).
Lanes measured: torch-gpu (2.11.0+rocm7.2 cast on the 9070), torch-cpu (same
build), Triton (triton-rocm 3.6.0 in-kernel cast), hip-intrinsic (hip_fp8.h
__hip_fp8_e4m3/__hip_fp8_e5m2 device conversion, gfx1201; swept only on an 8-value
test vector — flagged where used). hipBLASLt/rocBLAS expose no fp32->fp8
conversion API — they consume pre-converted FP8 buffers, so in that stack the
conversion is caller-side code (the FP8 Hammer's own harness uses a software RNE
codec that saturates). **Vulkan column: not measured.** VK_EXT_shader_float8
exists on this system (revision 1) and ggml carries GGML_TYPE_F8_E4M3, but no
per-value conversion entry point was found in the built libraries this session
(ggml_quantize_chunk is not exported by the built libggml-cpu). Every C-lane
verdict below covers the measured lanes and states this gap.

Two harness bugs were caught and their data discarded before any verdict was
written: C1's first triton subnormal histogram used a launch grid sized for the
sweep tensor against a 2^26-element buffer (garbage codes; rerun in C1c with the
correct grid — all zeros, as the other lanes show), and C1's monotonicity count
used a broken sort key (the "3 breaks" it printed were an artifact; C1c/C1d
re-measured 0 breaks with the sign-magnitude-correct test).

### #2
**Q:** What fraction of e4m3 codes lie below one in magnitude versus above one and does that allocation match the measured value histograms of Glimmer weights with a verdict given as the wasted-code percentage?

**Verdict:** 22.05% of e4m3fn's signed codes lie below 1 in magnitude (56 of 254), 77.95% at or above 1 — while 99.9987% of Glimmer's 29.78B weights are below 1. The allocation is inverted against the data: 11.81% of e4m3fn codes are larger than the largest Glimmer weight ever seen (max 34.25), and in total 67 of 256 byte codes (26.2%) are never produced by the full Glimmer weight set. Wasted-code percentage: **26.2%** (e5m2 is worse: 94 of 256, 36.7%, with 17.34% of its codes above the largest weight).

### #4
**Q:** How does shifting the e4m3 exponent bias by plus or minus one change the representable window and which bias minimises quantisation error on real Glimmer weight tensors with a verdict given as the best bias and its error?

**Verdict:** Shifting bias by -1 (to 6) doubles every representable value (window [2^-8, 896]); +1 (to 8) halves them (window [2^-10, 224]). On the full Glimmer weight set, unscaled rel RMS: bias 6 = 0.051184, bias 7 (standard) = 0.033801, bias 8 = 0.028113. **Best bias = 8 (standard +1), error 0.028113** — a 16.8% improvement, because Glimmer's mass sits low (median |w| = 2^-7.73; zero-collapse falls 11.64% -> 5.85%). Bias 6 is 51% worse than standard (zero-collapse 22.90%).

### #9
**Q:** For a hypothetical e4m3 variant with no infinity code, how many extra finite codes appear at the top end and does reusing the infinity slot for a finite value lower clipping error on weights with a yes or no verdict plus error change?

**Verdict:** **No — error change exactly 0.000000 on 86.1B real weights.** The no-Inf variant (which is E4M3FN) gains 7 extra finite magnitudes at the top (256, 288, 320, 352, 384, 416, 448; 14 codes with signs) over E4M3-STD's 120 positive finite codes. But no weight in either checkpoint exceeds 248 (Glimmer max 34.25, Qwen4 max 237.16 — and 237.16 rounds to 240, present in both tables), so FN and STD quantise every one of the 86,139,899,328 values identically (rel RMS 0.033801 = 0.033801 on Glimmer, 0.026621 = 0.026621 on Qwen4). The reused slot serves values real weights never reach.

### #13
**Q:** How dense are e4m3 codes near its maximum finite value compared with e5m2 near its maximum and which format wastes fewer top-end codes on values real tensors never reach as the verdict?

**Verdict (scope: the full weight sets of both checkpoints; activations extend this in tranche A1):** Both formats put the same share of codes in their top binade by construction (8 of 127 positive codes for e4m3, 4 of 124 for e5m2 — e5m2's top binade is sparser in code count but spans 28,672..57,344). Measured against real maxima: on Glimmer (max 34.25) e4m3fn wastes 11.81% of its codes above the largest value vs e5m2's 17.34%; on Qwen4 (max 237.16) e4m3fn wastes 3.15% vs e5m2's 12.90%. **e4m3 wastes fewer top-end codes on both models.**

### #18
**Q:** Which deciles of the Glimmer weight value distribution fall into which e4m3 binades and what share of codes serves the middle ninety percent of values as the verdict?

**Verdict:** Glimmer |w| deciles (log2): 5% = -11.23, 10% = -10.20, 25% = -8.86, median = -7.73, 75% = -6.83, 90% = -5.55, 95% = -4.30, 99% = -3.27. E4M3's smallest normal is 2^-6, so the bottom ~88% of weights live in the subnormal binade or the first normal binade; the middle 90% of values spans 2^-11.23..2^-4.30 — from four binades below the smallest normal to the second normal binade. **Share of e4m3fn codes serving the middle 90%: 16.5%** (42 of 254 codes). The other 83.5% of the code table serves the outer 10% of weights or nothing at all.

### #31
**Q:** In an e5m2 format using the e4m3 bias, where does the representable window sit relative to real weight ranges and what underflow-to-zero rate follows as the verdict?

**Verdict:** Bias 7 instead of 15 multiplies every representable value by 2^8: the window sits 256x too high — smallest subnormal 2^-8 instead of 2^-16, max finite 224 instead of 57,344. Underflow-to-zero on real weights: **Qwen4 3.986%** (vs 0.0106% at the correct bias), **Glimmer 22.90%** (vs 0.0917%). Rel RMS barely moves on Qwen4 (0.052908 vs 0.052765) because the lost values are its smallest; on Glimmer the same shift costs 0.067196 vs 0.052643.

### #32
**Q:** How many of the 256 codes in each format are ever produced when quantising the full Glimmer weight set and what is the unused-code count as the verdict?

**Verdict:** Over all 29,776,626,688 Glimmer weights: e4m3fn produces 189 of 256 codes — **67 unused**; e4m3std identical (189 produced, 67 unused — the two variants never diverge on this data, see #9); e5m2 produces 162 — **94 unused**. (Qwen4 beside it: e4m3fn 195 produced / 61 unused; e5m2 166 / 90.)

### #41
**Q:** How many subnormal codes does each format actually use on real tensors and what share of small weights live in the subnormal range as the verdict?

**Verdict (scope: weight tensors of both full checkpoints; activations extend this in tranche A1):** Glimmer: 75.33% of all e4m3fn outputs are subnormal codes, because 87.72% of the input mass lies below e4m3's smallest normal (2^-6). E5M2: 0.546% of outputs subnormal; 0.729% of mass below its smallest normal (2^-14). Qwen4: e4m3fn 28.00% of outputs subnormal (31.83% of mass below the smallest normal); e5m2 0.067% (0.090%). E4M3 on real weights is, in effect, a mostly-subnormal format.

### #42
**Q:** If subnormals were flushed to zero in e4m3, how much error would that add to Glimmer weights and is the added error below the baseline activation error as the verdict comparison?

**Verdict:** **No — it dwarfs it.** Flushing e4m3 subnormal outputs to zero raises Glimmer weight rel RMS from 0.033801 to 0.222875 (6.6x); the added component alone is sqrt(0.222875^2 - 0.033801^2) = 0.2203, roughly 8.5x the baseline FP8 activation error this program measured in wave-4 #4 (~0.026 rel for e4m3). With 75.33% of outputs subnormal (#41), FTZ deletes three quarters of the quantised weight set's small values.

### #45
**Q:** Which mantissa patterns are most and least common after quantising real weights into e4m3 and does the all-ones mantissa attract extra mass from rounding with its excess share as the verdict?

**Verdict:** Over the full Glimmer weight set in e4m3fn, mantissa-pattern shares (m = 0..7): 14.41%, 23.80%, 20.36%, 15.04%, 11.19%, 7.09%, 5.03%, **3.06%**. Most common: m=1 (23.80%). Least common: the all-ones m=7. **The all-ones mantissa does not attract extra mass — it is the most depleted pattern: 3.06% against a 12.5% uniform share, an excess of -76% relative.** Shares fall monotonically with m (after m=1) because real weights cluster toward binade bottoms.

### #53
**Q:** How finely does each format resolve values in the range most common for rotary embedding coefficients and which format gives lower error on that band with the band error as the verdict?

**Verdict:** Measured on Glimmer's actual rotary coefficient set (head_dim 128, theta 500000, cos+sin over positions 0..8191; 1,048,576 values in [-1, 1]): **e4m3fn band RMS error 0.012987 vs e5m2 0.025284 — e4m3 wins by 1.95x**, and wins every sub-band ([0,0.1): 0.001314 vs 0.002470; [0.1,0.5): 0.007400 vs 0.014840; [0.5,1]: 0.015802 vs 0.030689). Layers whose layer_rope_theta is 0 apply no rotation and are excluded by construction.

### #54
**Q:** How finely does each format resolve values in the range most common for layer norm gains and biases and which format gives lower error on that band with the band error as the verdict?

**Verdict:** On the real norm tensors (Glimmer 1,391,104 values, max 6.81; Qwen4 721,408 values, max 14.0 — gains clustered at O(1)): **e4m3 band error 0.02605 (Glimmer) / 0.02650 (Qwen4) vs e5m2 0.05194 / 0.05273 — e4m3 gives the lower error, ~2x**, on both models. (On Qwen4's norm tensors the e3m4 split is better still at 0.01336; neither model has norm biases to measure — gains only.)

### #55
**Q:** How finely does each format resolve values in the range most common for embedding rows in Glimmer with its large vocabulary and which format gives lower error on that band with the band error as the verdict?

**Verdict:** Glimmer's embedding (202,048-vocab; 1,344,831,488 values, max 2.875): **e4m3 band error 0.02689 vs e5m2 0.05286 — e4m3 lower by 1.97x.** The embedding's larger scale (RMS well above the projection tensors') puts its mass in e4m3's normal range, where the extra mantissa bit pays.

### #58
**Q:** What share of float32 weight values are already exactly representable in e4m3 before any rounding and how does that exact-hit share vary by layer type with the per-layer shares as the verdict?

**Verdict:** Exact-hit shares in e4m3fn by layer type — Glimmer: embed 5.43%, lm_head 5.41%, norm 5.33%, vision 4.49%, attn_q 1.36%, attn_o 1.36%, attn_k 1.32%, attn_v 1.32%, mlp_gate 1.39%, mlp_up 1.39%, mlp_down 1.39%. Qwen4: norm 4.51%, moe_router 3.57%, attn_v 2.47%, attn_k 2.05%, mlp_down 1.63%, attn_q 1.54%, attn_qkv 1.65%, attn_o 1.42%, mlp_gate 1.57%, mlp_up 1.88%, embed 0.77%, moe_gate 0.60%, moe_up 0.61%, moe_down 1.12%. The share tracks how many of a tensor's values happen to be dyadic with <=3 mantissa bits at the right scale — embedding/head/norm tensors run 3-4x the projection tensors' rate.

### #60
**Q:** If one mantissa bit in e4m3 were traded for one exponent bit only for embedding tensors, would range or precision dominate the error change with the winning allocation named as the verdict?

**Verdict:** **Precision dominates — the trade loses on both models' embeddings.** Trading mantissa for exponent (e4m3 -> e5m2 split) on embedding tensors: Glimmer 0.02689 -> 0.05286 (1.97x worse); Qwen4 0.02656 -> 0.05277 (1.99x worse). The reverse trade (e3m4, one more mantissa bit) is model-dependent: worse on Glimmer embeddings (0.07221), better on Qwen4's (0.01976, the best split there). But the exponent-ward trade named in the question loses everywhere; embedding error is governed by step size in the populated range, not by range.

### #64
**Q:** How does the optimal exponent-mantissa split differ between gate, up and down projection weights in a mixture-of-experts block at a fixed eight-bit budget with the best split per role as the verdict?

**Verdict:** It does not differ. On Qwen4's full MoE tensors (11.01B values per role), unscaled rel RMS by split — gate: e4m3 0.029432 / e3m4 0.165196 / e5m2 0.052674 / e2m5 0.330289 / e6m1 0.103368; up: 0.029309 / 0.163027 / 0.052677 / 0.326011 / 0.103366; down: 0.029401 / 0.165633 / 0.052690 / 0.331195 / 0.103428. **Best split for gate, up and down alike: e4m3**, with the full ranking identical across the three roles.

### #67
**Q:** How many e4m3 codes are spent on magnitudes larger than any value seen in the full Glimmer checkpoint and what is that headroom waste as the verdict percentage?

**Verdict:** Glimmer's largest weight magnitude is 34.25. E4M3fn codes with magnitude above that: **11.81% of the code space** (30 of 254 codes — magnitudes 36..448 in both signs) can never be produced. Headroom waste: **11.81%**. (E4M3-STD: 9.58%; the FN top row is the expensive part.)

### #86
**Q:** If the bias of e4m3 were chosen purely to centre the window on the measured Glimmer weight distribution, how far is that ideal bias from the standard bias with the offset as the verdict?

**Verdict:** **Offset +1 by measurement** — bias 8 gives the lowest error (0.028113 vs standard bias 7's 0.033801; bias 6 gives 0.051184; see #4). The naive centring calculation disagrees and is refuted by the same data: centring the format's log-window (centre ~2^-0.1 at bias 7) on the mass centre (median |w| = 2^-7.73, middle-90% centre 2^-7.77) implies an offset near +7 to +8, but bias 15 measured directly is catastrophic (rel RMS 0.239911, 178,560 clipped values). The binding constraint is the subnormal floor against the bottom-heavy mass, not the window centre; the error-optimal offset is **+1**.

### #88
**Q:** How does a hybrid that stores weights in e4m3 but biases the exponent field as in e5m2 change clipping on the largest weight tensors with the clipping count change as the verdict?

**Verdict:** The hybrid (e4m3 codes, bias 15) caps the window at 1.75 instead of 448. Clipping count change: **Glimmer 0 -> 178,560 values clipped; Qwen4 0 -> 130,264** — every weight above 1.75 saturates (concentrated in embed, lm_head and the vision tower, the largest-magnitude tensors), and rel RMS degrades 0.033801 -> 0.239911 on Glimmer (7.1x). The hybrid is a large net loss on real checkpoints.

### #109
**Q:** If e4m3 had one fewer NaN encoding and one more finite code at the bottom instead of the top, would small-value error improve more than large-value error worsens with the two error changes as the verdict?

**Verdict:** Modelled as one extra magnitude at half the current min subnormal (2^-10) for each sign, funded by NaN-pattern consolidation. On the full Glimmer weight set: **small-value error improves slightly** — zero-collapse falls 11.6439% -> 11.5768% (19.9M values rescued from zero; total rel RMS 0.033801 -> 0.033801, improvement below the sixth decimal) — and **large-value error worsens by exactly 0** (the table above the bottom code is unchanged). The trade is free but nearly worthless at this distribution: the rescued band (2^-11..2^-10) holds only 0.067% of weights.

Weights-leg results recorded but ideas left RUNNING pending the activation leg:
**#28** (requantisation order — weights leg: on both checkpoints e5m2-then-e4m3 loses less, rel RMS 0.056890 Glimmer / 0.052797 Qwen4, vs e4m3-then-e5m2 0.069122 / 0.069084; both chains are worse than direct quantisation to the target format) and
**#62** (optimal split by role — weights leg: e4m3fn best for every projection role on both models; exceptions: Qwen4 embed and both models' norm tensors prefer e3m4fn, Glimmer's small-scale attn/mlp classes prefer e5m2 because e4m3's window bottom dominates their error — full per-class table in weights_stats.json).

### #11
**Q:** How do e4m3 and e5m2 treat signed zero on conversion from float32 and does a negative zero input ever emerge as a nonzero output in any lane with a yes or no verdict per lane?

**Verdict:** Per lane (torch-gpu, torch-cpu, Triton, hip-intrinsic — both formats): +0.0 -> code 0x00 and -0.0 -> code 0x80 in **every** lane; the sign of zero is preserved and a negative zero **never** emerges as a nonzero output (0x80 IS negative zero). Note the campaign reference (fp8ref) itself maps -0.0 to +0 — the one place the reference and all lanes differ, and it is the reference's convention, not a lane behaviour.

### #20
**Q:** How many distinct NaN payloads can each format encode and do the hipBLASLt, rocBLAS, torch, Triton and Vulkan conversion paths preserve, canonicalise or drop payload bits with a verdict table by lane?

**Verdict:** Encodable NaN payloads: e4m3fn 1 per sign (2 total); e4m3std 7 per sign; e5m2 3 per sign (6 total). Lane table (Vulkan not measured — see the C-lane method note):
- torch (gpu + cpu, identical): **canonicalises** — every float32 NaN, any payload, either signalling class, becomes the m=all-ones pattern (e4m3fn 0x7F, e5m2 0x7F), sign preserved.
- Triton: **canonicalises** — to 0x7F (e4m3fn) / 0x7E (e5m2, m=2), sign preserved. A different canonical pattern than torch's.
- hip-intrinsic (hip_fp8.h device types): **canonicalises** — on the test vector a positive NaN became the sign-set pattern (0xFF e4m3fn, 0xFE e5m2); payload dropped, sign not preserved on that vector (single-vector evidence, flagged).
- hipBLASLt / rocBLAS: **no conversion path exists to grade** — the libraries consume pre-converted FP8 buffers and expose no fp32->fp8 conversion API; conversion in that stack is caller-side code (the FP8 Hammer's harness codec: software RNE, saturating, payload-oblivious by construction).
- **No measured lane preserves payload bits.**

### #21
**Q:** When a quiet NaN and a signalling NaN are cast into each format and back, which lanes turn signalling into quiet and what is the verdict count of lanes that preserve the distinction?

**Verdict:** **0 lanes preserve the distinction.** Every measured lane (torch-gpu, torch-cpu, Triton, hip-intrinsic) maps sNaN and qNaN inputs to the identical canonical NaN code for the format (see #20), so the round trip returns a quiet NaN in all cases — signalling-ness is destroyed at the cast, everywhere.

### #22
**Q:** Is NaN handling symmetric for positive and negative NaN inputs in each format and lane and what is the verdict list of any lane where sign changes the result?

**Verdict:** Symmetric in torch-gpu, torch-cpu and Triton for both formats (positive and negative NaNs map to mirror-image patterns differing only in the sign bit). **The one asymmetry found: hip-intrinsic** — on the 8-value test vector, a positive NaN input produced the sign-SET NaN pattern (0xFF / 0xFE) in both formats, so sign changed the result there (single-vector evidence; the finite-value conversions in the same lane were sign-symmetric, #106).

### #25
**Q:** When a value exceeds range in e5m2 does each lane saturate, produce infinity or wrap and what is the verdict behaviour per lane for the same over-range input?

**Verdict:** For a finite over-range input (e.g. 100,000): torch-gpu **produces infinity** (code 0x7C); torch-cpu **infinity** (0x7C); Triton **saturates** to 57,344 (0x7B); hip-intrinsic **saturates** (0x7B). No lane wraps. For an actual +Inf input the lanes split differently: torch -> Inf code; hip-intrinsic -> Inf code (0x7C); Triton -> 57,344 (it clamps even true infinity).

### #26
**Q:** When a value exceeds range in e4m3 FN does each lane saturate to max finite or produce NaN and what is the verdict behaviour per lane for the same over-range input?

**Verdict:** torch-gpu and torch-cpu **produce NaN** (code 0x7F) for every finite input above the 464 top midpoint — 44,428 of 250,895 sweep values took this path, all +1 code step from the reference's saturate. Triton **saturates** to 448 (0x7E) at every over-range input. hip-intrinsic **saturates** (500 and 1e30 both -> 0x7E) but maps a true +Inf input to the NaN code 0x7F. At the exact top midpoint (464) all lanes agree on 448; the divergence begins immediately above it.

### #34
**Q:** For values exactly halfway between two representable neighbours, which rounding direction does each lane choose in e4m3 and is it ties-to-even in every lane with a yes or no verdict per lane?

**Verdict:** **Yes in every measured lane** for all interior halfway points: over the full midpoint battery (252 values, both signs) plus every midpoint embedded in the 250k sweep, torch-gpu, torch-cpu and Triton each chose the ties-to-even neighbour everywhere below the top of the range (non-RNE count 0; D1's bucket analysis confines all torch mismatches to over-range inputs and the -0.0 convention). The single top midpoint (464) also rounds to the even neighbour (448) in all lanes; what differs above it is the overflow rule, graded in #26.

### #35
**Q:** For values exactly halfway between two representable neighbours, which rounding direction does each lane choose in e5m2 and is it ties-to-even in every lane with a yes or no verdict per lane?

**Verdict:** **Yes in every measured lane at every interior point** — 246 midpoints, non-RNE count 0 for torch-gpu, torch-cpu and Triton. One convention divergence at the single top midpoint (61,440): torch rounds to Inf (0x7C — the strictly-IEEE reading, where the unrepresentable 65,536 is the even neighbour), Triton saturates to 57,344 (0x7B), and the campaign reference's convention also lands on 57,344. Interior: unanimous ties-to-even.

### #51
**Q:** What happens to the sign bit and payload when negative infinity and negative NaN pass through each format conversion and which lanes drop the sign as the verdict?

**Verdict:** **No measured lane drops the sign.** -Inf: e4m3fn -> torch 0xFF (NaN, sign kept), Triton 0xFE (-448), hip-intrinsic 0xFF; e5m2 -> torch 0xFC (-Inf), Triton 0xFB (-57,344), hip-intrinsic 0xFE (NaN pattern, sign kept). -NaN: every lane returns its canonical NaN with the sign bit set (torch 0xFF, Triton 0xFF e4m3fn / 0xFE e5m2). Payloads are dropped everywhere (#20); signs are kept everywhere.

### #70
**Q:** Do different lanes disagree on whether the e4m3 FN top code is NaN or a finite maximum when reading the same byte pattern with the disagreement list as the verdict?

**Verdict:** **Disagreement list: empty.** Reading byte 0x7E back to float32 gives 448.0 (finite maximum) in torch and in Triton; byte 0x7F gives NaN in both. The lanes disagree about what over-range inputs WRITE (#26), not about what the top codes MEAN.

### #75
**Q:** How many representable e4m3 values have a terminating short binary expansion versus a long one and does expansion length predict conversion disagreement between lanes with the disagreement rate as the verdict?

**Verdict:** Every representable e4m3 value is a dyadic rational with a short terminating expansion by construction (<=4 significant bits: 1 implicit + 3 mantissa), so the short/long axis collapses — and empirically it predicts nothing: across the ~250k-value sweep, cross-lane code disagreements among finite in-range values numbered **0 at every expansion length (disagreement rate 0)**. All disagreement is concentrated at the range boundary (over-range inputs, #25/#26) and on NaN inputs (#20) — predicted by range position, not by expansion length.

### #95
**Q:** How uniform is the mapping from float32 values to e4m3 codes across the sign-magnitude ordering and are there monotonicity breaks in any lane conversion with the break count as the verdict?

**Verdict:** **Break count 0 in every measured lane.** On the positive half, codes are non-decreasing across the sorted sweep (table values, midpoints, near-boundary probes, 100k log-uniform values) for torch-gpu and Triton in both formats; on the negative half, byte codes are non-increasing exactly as sign-magnitude requires (0 true breaks — an increase would be a break — in 252/246 steps). (An earlier C1 count of "3 breaks" was a harness sort bug and is discarded; see the C-lane method note.)

### #101
**Q:** Do the lanes preserve NaN payloads through a float32 to FP8 to float32 round trip or do they substitute a canonical NaN and which lanes substitute as the verdict?

**Verdict:** **All measured lanes substitute; none preserves.** Canonical NaNs returned by the round trip: torch e4m3fn -> float32 0x7FF00000; Triton e4m3fn -> 0x7FC00000; torch e5m2 -> 0x7FE00000; Triton e5m2 -> 0x7FC00000. (Input payloads — quiet 0x400000, signalling 0x000001, maximal 0x3FFFFF — all collapse to these.) Inf round-trips exactly only through torch-e5m2; Triton-e5m2 returns 57,344, torch-e4m3fn returns NaN, Triton-e4m3fn returns 448.

### #102
**Q:** When infinity is an input to a GEMM operand conversion in each format, does it survive to the multiply or get clamped earlier and at which stage does each lane change it as the verdict?

**Verdict:** The change happens at the **conversion (cast) stage in every lane; the multiply never clamps**. Torch cast: +Inf -> NaN code in e4m3fn (changed at cast), +Inf -> Inf code in e5m2 (survives the cast). Triton cast: +Inf -> max finite in both formats (clamped at cast — it never reaches the multiply as a special value). Fed to the multiply (torch _scaled_mm, 16x16), an operand carrying the Inf/NaN code poisons its entire output row to NaN in both formats, with all other rows finite — propagation, not clamping, at the GEMM stage.

### #103
**Q:** When a tensor contains exactly one infinity among finite values, how does each format conversion of its neighbours behave and does the special value contaminate nearby codes with a yes or no verdict per lane?

**Verdict:** **No contamination** (measured on torch-gpu, both formats): converting [1.0, +Inf, 2.0, -Inf, 0.5] gives neighbour codes [0x38, 0x40, 0x30] in e4m3fn and [0x3C, 0x40, 0x38] in e5m2 — identical to converting the finite values alone. The other lanes' casts are elementwise kernels with no cross-element path; the direct test was run on torch-gpu.

### #104
**Q:** How does the presence of subnormal inputs affect conversion speed or correctness in each lane for each format with any lane that flushes them named as the verdict?

**Verdict:** **No lane flushes incorrectly and no lane slows down materially.** Correctness: 2^26 copies of a float32-subnormal input (1e-42) convert to code 0 in every lane and format — the correct result, since the value is below half of every FP8 min subnormal; across the sweep, all lanes' subnormal-range outputs matched the reference (the only sweep divergences are the top-of-range and -0.0 items in #25/#26/#11). Speed for 2^26 conversions, subnormal vs normal inputs: torch-gpu 0.571 ms vs 0.571 ms; Triton 0.568 ms vs 0.574 ms; torch-cpu 7.36 ms vs 6.82 ms (+8%, inside run spread, no cliff). No lane is named — there is no flusher on this stack.

### #105
**Q:** Are there input values for which two lanes produce e4m3 codes differing by more than one step and what is the largest code disagreement found as the verdict?

**Verdict:** **No — the largest in-table disagreement is 0 steps.** Over ~250k sweep values per format, no pair of lanes ever differed by even one step on any value that both mapped into the finite table (max step difference 0, count of >1-step differences 0). Every cross-lane disagreement is a category disagreement at the boundary, not a step disagreement: finite-448 vs NaN for over-range e4m3fn inputs (torch vs Triton/hip-intrinsic) and finite-57,344 vs Inf for over-range e5m2 inputs (Triton/hip-intrinsic vs torch).

### #106
**Q:** Is e4m3 conversion exactly sign-symmetric in every lane, so that quantising a negated input always yields the negated code, with the verdict being the count of asymmetric cases over a full-range sweep?

**Verdict:** **Asymmetric cases: 0** in torch-gpu, torch-cpu and Triton over the full ~250k-value sweep (both formats; -0.0 -> 0x80 counted as the negation of 0x00). hip-intrinsic was symmetric on every finite test-vector value; its single asymmetric case is the NaN input of #22 (positive NaN -> sign-set pattern), which sits outside this idea's finite sweep.

## Remaining FMT ideas after session 2

- **Tranche A1 (activations, 21)** — DONE in session 3 (see "Tranche A1 —
  activations" above): #5, #10, #15, #19, #30, #33, #43, #46, #48, #52, #59, #61,
  #63, #66, #68, #87, #89, #94, #97, #108, #110. Capture via the fp8cap
  eval-callback tool for BOTH models (the partial-forward plan for Glimmer was
  unnecessary — the tree has a muse-glimmer implementation).
- **RUNNING with weights legs recorded:** #28, #62 — COMPLETED by A1 (both legs
  now recorded; see the A1 section).
- **Splits addendum (Cory, Dec 31 ~6:11 PM):** S0 anchor grades + S1 full-checkpoint
  ladder run next (fp8run-SPLITS.md), before SCALE.

## Tranche A1 — activations (session 3, Dec 31, 2026)

Capture tool: **fp8cap** (llama.cpp eval-callback capture, built in-tree at
~/wave4-llama; source embedded in jobs/a1_capture.py). NOTE — session 2's recon
concluded Glimmer needed a hand-rolled partial forward; that was wrong. The tree
at ~/wave4-llama/src contains a muse-glimmer model implementation and
examples/eval-callback; session 2's recon looked at the wrong directory level.
Glimmer captured through the same tool as Qwen4.

Runs: Qwen4 UD-Q4_K_M and Glimmer **baseline Q4_K_M** (the #94 weights file),
one embedded ~1,100-word mixed prompt (1,087 / 1,012 tokens), 256-token prefill
chunks + 24 greedy decode steps, flash-attention disabled so kq_soft_max
materialises. Per-tensor-name reservoirs (cap 16,384/name) + online stats.
Analysis pools: 4,000,000 reservoir values per model from named hidden-state
classes (probability/router/gate/mask/cache classes excluded from the general
pool; cache classes used separately for #59/#62/#63). All grading uses the
campaign BulkFP8 quantisers (fp8ref-verified tables, RNE). **Rankings are
reported on clamped relRMS** (overflowed elements clamped to max-finite) after
the finite-only grade was caught hiding overflow — see #62.

### #5
**Q:** How does shifting the e5m2 exponent bias by plus or minus one change overflow frequency on Qwen4 activations and which bias gives the lowest combined overflow and rounding error as the verdict?

**Verdict:** **No change — a three-way tie.** Overflow is 0.000% at bias 14, 15 and 16 (pool max |x| ~131 sits far inside even the bias-14 window), and total relRMS is 0.05285 at all three. Extended scan (bias 10–20, 8 decimals): finite and clamped relRMS identical at every bias (0.05285259; bias 10 reads 0.05285261). The only quantity that moves is the flushed-to-zero share: 0.286% / 0.148% / 0.079% at bias 14 / 15 / 16 (2.759% at bias 10, 0.006% at bias 20) — values so small their error weight is nil. Lowest combined overflow + rounding error: all biases tie.

### #10
**Q:** For a hypothetical e5m2 variant with no infinity code, does reusing that slot for a finite value reduce saturation on activations enough to matter with a verdict given as saturation count change?

**Verdict:** **Saturation count change: 0 — it does not matter at all.** Under IEEE e5m2, 0 of 4,000,000 values in either model's pool saturate to Inf (largest |activation| seen ~262 vs the e5m2 top midpoint 61,440), so the no-Inf variant's extra finite code is never used and relRMS is unchanged (QW 0.05285 -> 0.05285; GL 0.05253 -> 0.05253). On real activations the Inf slot is dead capacity either way.

### #15
**Q:** Where do spacing jumps double inside one binade for each format and does that doubling point coincide with a high-density region of real activation histograms with a verdict given as the histogram mass at the jump?

**Verdict:** **Yes — the jump sits in the densest octave of both models.** Spacing doubles at the binade starts 2^k in both formats (step is constant inside a binade; there is no intra-binade jump). Qwen4: median |x| 0.0707, and the octave around the median's binade start 2^-4 holds **0.108** of all mass — the heaviest octave in the distribution. Glimmer: median 0.4251, octave around 2^-1 holds **0.181**, also the heaviest. Histogram mass at the jump: 0.108 (QW) / 0.181 (GL).

### #19
**Q:** Which deciles of the Qwen4 activation value distribution fall into which e5m2 binades and what share of codes serves the middle ninety percent of values as the verdict?

**Verdict:** **47 of 124 e5m2 magnitude codes (37.9%) serve the middle 90%** (band [0.00061, 1.85]). Decile -> binade map (|x| deciles): d1 [0, 0.00221] -> binades -9 and below (its floor is the zero mass), d2 [0.00221, 0.00839] -> -9..-7, d3 -> -7..-6, d4 -> -6..-5, d5 -> -5..-4, d6 -> -4..-3, d7 -> -3..-2, d8 -> -2..-1, d9 -> -1..0, d10 [1.15, 36.5] -> 0..5. Nine of ten deciles live below 2^0; the top decile alone spans six binades.

### #28 — COMPLETE (weights leg in the FMT B-tensor section)
**Q:** What error results from quantising in e4m3 then requantising in e5m2 versus the reverse order and which order loses less information on mixed weight and activation data as the verdict?

**Verdict:** **e5m2-then-e4m3 loses less on activations too — the order that wins on weights wins everywhere.** Qwen4 pool: e4m3->e5m2 0.06924 vs e5m2->e4m3 **0.05285**. Glimmer pool: 0.06855 vs **0.05253**. The winning chain's error is indistinguishable from plain e5m2 alone: e5m2's coarse grid nests inside e4m3's finer one where the windows overlap, so the second pass is nearly free. The losing chain is worse than either single quantisation (0.069 vs 0.0265 / 0.0529) — the coarse second pass re-rounds the fine grid and the errors compound.

### #30
**Q:** In an e4m3 format using the e5m2 bias, where does the representable window sit relative to real activation ranges and what clipping rate follows as the verdict?

**Verdict:** **Catastrophic — the borrowed bias throws away the octaves activations live in.** The bias-15 e4m3 window is [7.63e-06, 1.75], eight octaves below e4m3fn's. Share of activations above its maximum (saturating): **5.52% Qwen4, 15.17% Glimmer**; flushed-to-zero 0.079% / 0.002%. relRMS 0.45314 (QW) / 0.72931 (GL) vs 0.02649 / 0.02644 for e4m3fn — 17x / 28x worse. The bias is not a detail of the format; it is the window position.

### #33
**Q:** How many of the 256 codes in each format are ever produced when quantising the full Qwen4 activation set and what is the unused-code count as the verdict?

**Verdict:** **E4M3FN: 195 of 256 codes produced, 61 unused. E5M2: 163 of 256, 93 unused.** (4M-value reservoir sample of the full capture; unused counts are upper bounds — a code absent from the sample may exist in the full set. E5M2's unused codes are its deep-exponent rows; e4m3fn's are its extreme-magnitude codes.)

### #43
**Q:** If subnormals were flushed to zero in e5m2, how much error would that add to Qwen4 activations and is the added error below the baseline quantisation error as the verdict comparison?

**Verdict:** **Added error +0.00000000 — yes, immeasurably below baseline.** 28,724 pool values (0.72%) land on e5m2 subnormal codes; flushing them moves relRMS from 0.05285259 to 0.05285259 at 8 decimals. Contrast #42 (Glimmer weights in e4m3fn: 75.3% of outputs subnormal, FTZ catastrophic at 0.0338 -> 0.2229). FTZ danger is a property of the distribution's subnormal mass, not of the format.

### #46
**Q:** Which exponent values are never produced by real Glimmer activations in e5m2 and how many exponent rows of the code table are dead as the verdict?

**Verdict:** **7 of 31 finite exponent rows are dead.** Glimmer activations produce e5m2 exponent fields 0-23 only; fields 24-30 never occur, and the overflow-to-Inf count is 0. Nearly a quarter of e5m2's exponent range is unused headroom on this model.

### #48
**Q:** Does the sign of e5m2 rounding error correlate with the sign of the input value itself, with the verdict being the correlation between input sign and error sign over a real Glimmer activation set?

**Verdict:** **No usable correlation: r = -0.0452** (n ~ 4.0M). Mean error is +2.813e-03 for negative inputs and -2.453e-03 for positive inputs — errors lean toward zero (the expected round-to-nearest shrinkage on a distribution dense near grid midpoints), symmetric in mechanism and far too weak to exploit or to fear.

### #52
**Q:** How finely does each format resolve values in the range most common for attention scores after softmax and which format gives lower error on that specific band with the band error as the verdict?

**Verdict:** **E5M2 wins the softmax band by ~13x — the one place e4m3fn is nearly unusable.** Post-softmax modal band [p10, p90] of captured attention probabilities: Qwen4 band [1.93e-06, 0.00193] — E5M2 absRMS 2.209e-05 / relRMS **0.0502** vs E4M3FN absRMS 3.016e-04 / relRMS **0.6851**. Glimmer band [3.07e-07, 0.00172] — E5M2 relRMS **0.0524** vs E4M3FN **0.7466**. The band sits almost entirely below e4m3fn's minimum normal (2^-6 = 0.0156), in its subnormal desert where it has 8 codes per octave collapsing to none; e5m2's subnormal staircase (down to 2^-16) resolves it at normal quality. For attention probabilities, e5m2 is the right 8-bit format and e4m3fn is the wrong one.

### #59
**Q:** What share of float32 activation values are already exactly representable in e5m2 before any rounding and how does that exact-hit share vary by layer type with the per-layer shares as the verdict?

**Verdict:** **Essentially zero almost everywhere — exact hits are a rounding-error rounding error.** Shares are 0.000-0.003% for nearly every layer type in both models, in both formats. Exceptions: Qwen4 recurrent state 1.705% (identical in e5m2 and e4m3fn — dyadic values both grids contain), Qwen4 embedding 0.079%, Glimmer embedding 0.201%. Qwen4 KV cache reads 41.96% / 42.18% raw, but that is an artifact of unwritten cache slots (K pool 36.88% zeros, V pool 44.15%); restricted to nonzero values: K 0.380% (e5m2) / 0.768% (e4m3fn), V 0.407% / 0.783% — still the highest hidden-state class, with e4m3fn doubling e5m2.

### #61
**Q:** If one exponent bit in e5m2 were traded for one mantissa bit only for attention output tensors, would range or precision dominate the error change with the winning allocation named as the verdict?

**Verdict:** **Precision dominates — the bit-traded format halves the error.** Attention outputs, zero overflow in either format on both models: e4m3 (the traded allocation) relRMS 0.02631 (QW) / 0.02646 (GL) vs e5m2 0.05302 / 0.05283. Attention outputs never touch e5m2's extra range; its mantissa poverty is pure cost there.

### #62 — COMPLETE (weights leg in the FMT B-tensor section)
**Q:** How does the optimal exponent-mantissa split differ between weight tensors and activation tensors when both are scored at a fixed eight-bit budget with the best split per role as the verdict?

**Verdict (clamped relRMS; the finite-only grade was caught hiding overflow and all rankings were re-done):** **E4M3 is the best general split for activations as well as weights.** E4M3FN (or its IEEE twin, identical tables below the top codes) wins nearly every activation role on both models at ~0.026 vs E5M2's ~0.053: QW embd 0.02622, norm 0.02642, ffn 0.02640, residual 0.02701, state 0.04962, result 0.02717; GL embd 0.02685, norm 0.02676, attn 0.02669, ffn 0.02637, residual 0.02598. Exceptions, all the same mechanism — the role's range fits E3M4's +-15.5 window, so its extra mantissa bit is free: QW attn_linear -> E3M4 0.02311, QW attn_full (KV cache) -> E3M4 0.02151, QW cache-K -> E3M4 0.01332 (#63). Two traps recorded: (1) E1M6 "won" almost every role on the finite-only grade (0.0022-0.0134) purely because the grade excluded its overflowed elements from the error while keeping their x^2 in the denominator — clamped, E1M6 collapses to 0.31-0.80 with overflow shares 2.3-30.0%; it podiums nowhere. (2) On Glimmer ffn/residual, E4M3FN beats IEEE E4M3S on the clamped metric (0.0264 / 0.0260 vs 0.0486 / 0.0474) despite tying on finite values — FN's saturation at 448 vs the IEEE variant's Inf past 240 is worth real error on wide tensors. Combined with the weights leg (e4m3fn best for projection roles; e3m4fn for Qwen4 embed + norm classes): the split ranking is a window-fit question — e4m3 by default, e3m4 wherever the range fits.

### #63
**Q:** How does the optimal exponent-mantissa split differ between key tensors and value tensors in the KV cache at a fixed eight-bit budget with the best split per role as the verdict?

**Verdict:** **K wants E3M4 on both models; V splits.** K: Qwen4 cache-K best E3M4 clamped 0.01332 (e4m3fn 0.02639, e5m2 0.05280); Glimmer K (Kcur_rope) best E3M4 0.01342 with zero overflow. V: Glimmer V best E3M4 0.01360, zero overflow; Qwen4 cache-V best E4M3FN 0.02665. The mechanism is range: Glimmer's K/V and Qwen4's K live inside E3M4's +-15.5 window (K ranges +-9.3..11.2), so the extra mantissa bit halves error; Qwen4's V cache reaches +-28.2, overflows the window, and E4M3FN's wider range wins it back.

### #66
**Q:** What code density does each format place around typical residual-stream magnitudes in Qwen4 and does local density predict local error with the correlation as the verdict?

**Verdict:** **Density predicts local error only inside the subnormal tail; in the normal range the question is degenerate.** Per-octave table (Qwen4 pool): E4M3FN places a constant 8 codes/octave across every normal binade and its local relRMS is flat there (0.0242-0.0286 over 2^-6..2^3); density falls 4 -> 2 -> 1 -> 0 through the subnormal octaves (2^-9..2^-14) and local error climbs 0.048 -> 0.096 -> 0.19 -> 0.39 -> 1.00 in lockstep. E5M2 places a constant 4 codes/octave at every octave including the deep ones, and its local error is flat everywhere (0.0468-0.0545). The naive correlation over bins (-0.986 for e4m3fn) is entirely the subnormal staircase; where density cannot vary, it cannot predict. (E5M2's correlation is NaN — zero density variance.)

### #68
**Q:** How many e5m2 codes are spent on magnitudes smaller than any nonzero value seen in Qwen4 activations and what is that floor waste as the verdict percentage?

**Verdict:** **Floor waste: 0 codes (0.0%).** The smallest nonzero |activation| in the Qwen4 pool is 1.32e-09 — smaller than e5m2's smallest positive code (2^-16 ~ 1.5e-5) — so no positive code sits below the activation floor; the entire subnormal staircase is in use. (The floor values themselves flush to zero; that cost is #43's, and it is nil.)

### #87
**Q:** If the bias of e5m2 were chosen purely to centre the window on the measured Qwen4 activation distribution, how far is that ideal bias from the standard bias with the offset as the verdict?

**Verdict:** **The offset is undefined — the premise fails on this distribution.** Clamped and finite relRMS are identical to 8 decimals at every bias from 10 to 20 (0.05285259; bias 10 finite reads 0.05285261), with zero overflow throughout: relative error is scale-invariant inside the window, and on this distribution both window edges carry negligible error weight, so total error does not select a bias. What bias selects is only which tiny values flush (2.7591% of values at bias 10 vs 0.0058% at bias 20). The standard bias 15 is not measurably suboptimal; "ideal bias" has no answer here, and any tool that reports one is reading print-precision noise. (An earlier pass of this analysis printed "ideal bias 20, offset +5" from a 5-decimal tie-break; retracted — see CAMPAIGN-LOG session 3.)

### #89
**Q:** How does a hybrid that stores activations in e5m2 but biases the exponent field as in e4m3 change zero-collapse on the smallest activation tensors with the collapse count change as the verdict?

**Verdict:** **Zero-collapse multiplies ~186x: 749 -> 139,402 (+138,653).** Measured on a clean pool of Glimmer's three smallest-RMS named classes (attn_o_proj, attn_gated, ffn_swiglu; 2,000,000 values): standard e5m2 collapses 749 values to zero; the bias-7 hybrid collapses 139,402. Bias 7 lifts the representable window eight octaves, and small-tensor values fall off the bottom wholesale. (A first pass on a contaminated pool of unnamed node tensors read 38 -> 9,958; the clean-pool numbers replace it.)

### #94
**Q:** Which single code in each format, if corrupted to its neighbour, causes the largest change in a real layer output with that code and its output change as the verdict?

**Verdict:** **A single systematically corrupted code costs more than the layer's whole quantisation error.** Method: every occurrence of each code in the captured tensor corrupted to its neighbour code, pushed through the real layer (Glimmer baseline Q4_K_M weights, GPU matmul), output delta vs the clean quantised output. ffn_norm-24 / E4M3FN: worst code **0xB9 (-1.125)**, 29,648 occurrences -> output delta **0.0205** (plain quantisation delta 0.0151). ffn_norm-24 / E5M2: worst 0x3D -> **0.0459** (plain 0.0300). attn_norm-24 / E4M3FN: worst 0xB9 -> **0.0110** (plain 0.0092). attn_norm-24 / E5M2: worst 0xBD -> **0.0243** (plain 0.0187). Corruption damage is not diluted by a code's share — the worst code is a mid-magnitude, high-occurrence code, and flipping all of it moves the output 1.2-1.5x as much as quantising the tensor at all.

### #97
**Q:** For a value drawn from the measured Glimmer activation distribution, what is the probability that e5m2 represents it with lower relative error than e4m3 despite the lost mantissa bit, with the verdict being that win probability split by magnitude band?

**Verdict:** **P(e5m2 wins) = 0.024 overall — and the win is entirely a deep-subnormal phenomenon.** By band: |x| < 2^-10 -> **0.991** (e5m2 wins nearly every value), 2^-10..2^-6 -> 0.333, |x| >= 2^-6 -> **0.000** (e5m2 does not win a single value in e4m3fn's normal range). The formats partition the number line: below 2^-6 e5m2's staircase exists and e4m3fn's barely does; above it, the mantissa bit decides everything.

### #108
**Q:** What share of real activation values fall within half a step of a rounding boundary in each format and how does that share predict sensitivity to rounding mode with the share as the verdict?

**Verdict:** **Boundary share: E4M3FN 0.097, E5M2 0.100 — exactly the uniform expectation (0.10), so rounding-mode sensitivity sits at baseline, not elevated.** (Share within 5% of a step of a rounding midpoint; mean |distance|/step 0.254 / 0.250 vs the uniform 0.25.) Activation values are uniformly distributed inside rounding intervals in both formats — no clustering at boundaries for a rounding-mode change to exploit or to fear.

### #110
**Q:** Which format gives lower error on values drawn from a pure exponential distribution matched to measured activation tails and does the ranking flip at some tail weight with the flip point as the verdict?

**Verdict:** **No flip point exists — e4m3fn wins at every tail weight.** Measured tails: p50 0.211, p90 1.79, exponential rate 0.609. Pure exponential: e4m3fn 0.02651 vs e5m2 0.05272. Mixture scan (exponential mixed with the measured distribution, weight w = 0 -> 1): the ranking never flips. Fattening the tail toward exponential does not rescue e5m2, because the measured distribution's mass already sits in e4m3fn's strong range and the exponential's extra tail mass lands where both formats are proportionally spaced.
