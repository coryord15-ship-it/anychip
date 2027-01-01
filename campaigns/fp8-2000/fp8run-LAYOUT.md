# FP8 campaign — LAYOUT family verdicts (#441–550)

Session 6, Dec 31, 2026 – Jan 1, 2027. Lanes: fp8bench (raw hipBLASLt) on the RX 9070 XT, torch 2.11.0+rocm7.2 _scaled_mm, Triton hand kernels; Linux, ROCm 7.2.4. Raw results: layout_bench.json, layout_torch1.json, layout_torch2.json, layout_triton.json (PC ~/fp8-2000-run-out/, fetched copies in the campaign dir). Timings are interleaved-round medians unless a cell is a library pick time.

### #441
**Q:** Does NN gain any fast FP8 kernel in hipBLASLt on gfx1201 when A and B are both row-major, with verdict as best kernel name and time ratio against TN at the same shape?
**Verdict:** **Yes — NN has real FP8 kernels in hipBLASLt on gfx1201: 16 candidates, pick 0.2488 ms at 2048x2048x4096 vs TN's pick 0.2101 ms (NN/TN = 1.18x), and at 512^3 NN's pick (0.0129 ms) is the fastest of the four orientations.** hipBLASLt exposes solution indices, not kernel names; by index, NN's pick is 9322 at 512^3. The old 'NN has no fast FP8 kernel' record is dead at the library level too (cf. the Hammer's F2 correction).

### #442
**Q:** Does NT gain a fast FP8 kernel in hipBLASLt on gfx1201 when only B is transposed, with verdict as best kernel name and time ratio against TN at the same shape?
**Verdict:** **NT also has a full candidate set (16) in every shape tested, but its pick is the worst-calibrated: at 2048x2048x4096 NT's pick is the slowest of the four (0.2568 ms, pick/best ratio 1.60), while at (256,4096,1024) its pick is exactly optimal (ratio 1.0).** NT vs TN at the big shape: pick 0.2568 vs 0.2101 ms — TN's pick is 1.22x faster, but NT's best candidate beats its own pick by 1.6x, so the gap is pick quality, not kernel existence.

### #443
**Q:** Does TT gain a fast FP8 kernel in hipBLASLt on gfx1201 when both operands are transposed, with verdict as best kernel name and time ratio against TN at the same shape?
**Verdict:** **TT has kernels everywhere (16 candidates) and is shape-sensitive: competitive at 2048x2048x4096 (pick 0.2209 ms, second fastest) but the slowest by far at (256,4096,1024) — pick 0.0549 ms vs TN 0.0339 (1.62x), pick/best 2.11.** TT is the orientation where shape changes the answer most.

### #444
**Q:** Does TN remain the only fast FP8 orientation in rocBLAS when all four orientations are swept, with verdict as per-orientation kernel existence and relative speed?
**Verdict:** **DONE-NEGATIVE: rocBLAS exposes no FP8 GEMM on this install at all — there is no rocblas FP8 entry point to sweep (rocBLAS headers absent, ROCm 7.2.4 runtime only; torch's FP8 dispatches to hipBLASLt, whose own log shows the internal entry name rocblaslt_matmul).** The orientation question for rocBLAS is empty: TN is not 'the only fast orientation', FP8 is simply not in rocBLAS's surface here; all four orientations live in hipBLASLt (#441–443).

### #445
**Q:** Does torch _scaled_mm expose a fast FP8 path for any orientation other than its preferred one, with verdict as which input layouts run natively versus fall back or error?
**Verdict:** **torch _scaled_mm runs exactly one layout natively: A row-major + B column-major (the TN canonical form). The other three combinations (NN, both-col-major, A-col-major) all error with 'Only multiplication of row-major and column-major matrices is supported' — nothing falls back, nothing silently copies into place at the API level.** Other orientations are reachable only by materialising a transpose first (#469 prices that).

### #446
**Q:** Does Triton FP8 GEMM care about orientation at all when block pointers encode the transpose, with verdict as speed spread across NN, NT, TN and TT at fixed tile size?
**Verdict:** **Triton cares a lot, and its ranking inverts hipBLASLt's: at 1024^3 with a fixed 64x64x32 tile, NT (B in col-major storage) is fastest (0.0644 ms), then TT (0.0710) and NN (0.0720), and TN — the library's favourite — is slowest (0.1059 ms, 1.64x spread).** In a hand kernel, 'orientation' is just which operand streams contiguously along K; there is no preferred-orientation magic to inherit.

### #447
**Q:** Does Vulkan FP8 GEMM show a different orientation ranking than the ROCm lanes, with verdict as per-orientation speed order on the same shapes?
**Verdict:** **BLOCKED — no per-value FP8 conversion/GEMM entry point exists in the built Vulkan libraries on this system (same missing piece as #270/#354).** The ROCm side of the comparison is measured (#441–443 hipBLASLt, #446 Triton); the Vulkan side cannot be run.

### #448
**Q:** When a row-wise scale vector for A is used under a transposed A layout, does the kernel read it correctly without a hidden transpose, with verdict as error against a scalar-scale reference and any extra copy time?
**Verdict:** **RowWise scales are read correctly — no hidden transpose, no axis mix-up: with scale_a (M,1) and scale_b (1,N) both supplied, the output matches the correct-axis fp64 reference to 0.0017 (exactly bf16-output rounding).** Two qualifications: RowWise is only accepted with BOTH scales present (single-sided is an 'Invalid scaling configuration' error), and it forces bf16 output (fp32 out is rejected by hipBLASLt). Giving A in col-major storage under RowWise errors outright ('Only multiplication of row-major and column-major...') rather than misreading the scale. (An early pass of this leg recorded relerr 0.38 — that was my reference applying scale_b along the wrong axis; the probe that separates the two references puts the kernel on the correct axis at 0.0017 and my buggy reference at exactly the recorded 0.38.)

### #449
**Q:** When a column-wise scale vector for B is used under a transposed B layout, does the scale apply along the wrong axis in any lane, with verdict as error pattern by output row versus column?
**Verdict:** **No wrong-axis application in the measured lane: the column-wise B scale lands on output columns (the #448 separation test — correct-axis reference 0.0017 vs wrong-axis reference 0.38 — is decisive).** The error pattern a wrong-axis application would produce (a smooth 38% distortion correlated with the scale vector) is absent; what remains is bf16 output rounding.

### #450
**Q:** Does swapping scale layout from per-row to per-column for the same FP8 operand change kernel pick, with verdict as chosen kernel name and speed before and after the swap?
**Verdict:** **Swapping per-tensor for per-row/per-column scales changes the route, not the logged descriptor: the HIPBLASLT_LOG API trace is line-for-line identical between TensorWise and RowWise calls, but RowWise forces bf16 output and costs +17% time at 2048x4096x2048 (1.039 ms vs TensorWise-fp32-out 0.888 ms).** hipBLASLt exposes no kernel name to compare; by the only observables available (output-type eligibility + time), the swap selects a different internal solution family.

### #451
**Q:** Does a scale stored as FP32 versus BF16 change the FP8 kernel pick or speed for transposed operands, with verdict as pick change and time delta at fixed shape?
**Verdict:** **Scale dtype is an eligibility gate, not a pick knob: bf16 scales are rejected in both modes ('Invalid scaling configuration' — TensorWise wants fp32 singletons, RowWise wants fp32 vectors).** There is no bf16-scale kernel to pick, at any shape; scales on this stack are fp32 or the call does not run.

### #452
**Q:** Does leading dimension equal to the exact row length beat LD padded to a multiple of 16 for FP8 A in TN, with verdict as speed and pick at each padding step?
**Verdict:** **Exact LD is not beaten by padding: TN e4m3 at 1024^3, padA sweep 0/1/8/16/24/32 gives pick times 0.0385/0.0405/0.0394/0.0392/0.0397/0.0388 ms — flat within ~5%, no padding step wins systematically.** (The one sharp LD effect is on the B side at +1 — #453.)

### #453
**Q:** Does LD plus one on FP8 A destroy performance or change the kernel in any lane, with verdict as speed ratio and pick change between LD and LD plus one?
**Verdict:** **LD+1 hurts exactly one place: B-side in hipBLASLt — pick 0.0483 ms vs 0.0386 at exact LD (+25%), and the pick degrades (pick/best 1.87 vs ~1.3). A-side +1 costs only +5%. It never faults and never changes correctness (rel_l2 0); in the torch lane, byte-offset views of A at offsets 0–16 all run at flat times (0.171–0.178 ms).** LD+1 is a B-side performance trap in the library lane, not a correctness hazard.

### #454
**Q:** Does LD not a multiple of 32 force a fallback FP8 kernel even when the shape itself is tile-friendly, with verdict as kernel name and slowdown at LD offsets 8, 16 and 24?
**Verdict:** **No fallback cliff at LD offsets 8/16/24: e4m3 pick times stay in 0.0388–0.0397 ms across the whole pad sweep on both sides; the pick stays in the same solution family.** The only non-multiple-of-16 effect in the sweep is the +1 case on B (#453); 'not a multiple of 32' by itself costs nothing.

### #455
**Q:** Does LD not a multiple of 64 hurt FP8 more than it hurts BF16 at the same shape, with verdict as relative slowdown FP8 versus BF16 for the same LD sweep?
**Verdict:** **FP8 is hurt more than BF16, and only at LD+1 on B: BF16's padB sweep is flat (0.0369–0.0383 ms, +1% at +1) where FP8 pays +25% at the same offset; at offsets 8–32 both formats are flat.** The LD+1 penalty is an FP8-kernel property, not a generic GEMM property.

### #456
**Q:** Does padding only the K dimension of an FP8 operand change accuracy through padded zeros being read as data, with verdict as output error with and without explicit zeroing of the pad?
**Verdict:** **Padded zeros are never read as data: the torch lane cannot run K=4095 at all (K must be divisible by 16), and its zero-padded route reproduces the fp64 reference exactly (relerr 0.0 — padded zeros contribute exactly nothing, cf. #428); the raw hipBLASLt lane runs odd K natively at a +16% tail tax (pick 0.2399 vs 0.2069 ms at K=4096).** Accuracy is identical either way; only the route differs.

### #457
**Q:** Does a misaligned base address offset by 1 byte change FP8 kernel pick or fault in hipBLASLt, with verdict as pick, speed and error status across offsets 0 through 16 bytes?
**Verdict:** **A base address offset by 1 byte changes nothing in the torch lane: offsets 0,1,2,4,8,16 bytes all accepted, all exact (relerr 0 vs the aligned reference), times flat at 0.171–0.178 ms.** No fault, no pick change observable through torch — the lane absorbs byte misalignment (the Triton lane agrees: #506, +8% at +1 byte worst case).

### #458
**Q:** Does a base address aligned to 16 bytes but not 64 bytes lose FP8 vectorized loads, with verdict as speed at 16, 32, 64 and 256 byte alignment?
**Verdict:** **No vectorisation cliff across alignment steps: A at byte offsets 0/16/32/64/256 times 0.642/0.646/0.652/0.642/0.639 ms at 2048x4096x2048 — flat.** Whatever load width the kernel uses, it does not depend on these base alignments in the torch lane.

### #459
**Q:** Does a base address aligned to 256 bytes unlock a different FP8 kernel than 64 byte alignment, with verdict as kernel name and speed at each alignment?
**Verdict:** **256-byte alignment unlocks nothing over 64-byte: same sweep as #458 — the 256B point (0.639 ms) is the fastest by 0.5%, inside noise, with the same solution family throughout.** There is no alignment tier above 'aligned enough' on this lane.

### #460
**Q:** Does alignment of the output buffer matter more than alignment of the FP8 inputs, with verdict as speed loss when only C is misaligned versus only A or only B?
**Verdict:** **Output alignment is the one that costs: misaligning only C by 4 bytes in the Triton lane costs +21% (0.0821 vs 0.0680 ms), while misaligning A or B costs ~nothing (#457/#506).** If one buffer gets the alignment budget, it should be the output — scattered/narrowed stores degrade before loads do (cf. #545).

### #461
**Q:** Does alignment of the scale buffers affect FP8 speed, with verdict as time delta when scales are offset by 4 bytes versus fully aligned?
**Verdict:** **Scale-buffer alignment is a non-issue: a scale tensor offset by 4 bytes is accepted and runs at 0.188 ms vs 0.183 ms aligned (+3%, inside run-to-run spread).** Scales are read once per row/tensor; their alignment has no measurable channel to speed.

### #462
**Q:** In strided batched FP8 GEMM, does a batch stride that is not a multiple of 16 change the pick, with verdict as per-stride kernel name and speed?
**Verdict:** **The question is not expressible in either lane: fp8bench's batched mode offers exactly two batch-stride regimes (full = operand size, or 0 = broadcast) and torch rejects batched FP8 outright ('mat1 must be a matrix'), so a non-multiple-of-16 batch stride cannot be requested, and the pick cannot change in response to it. Between the two expressible regimes the pick is identical (solution 9582) and so is the time (0.0128 vs 0.0129 ms for 8x256^3).**

### #463
**Q:** In strided batched FP8 GEMM, does a zero stride on B to broadcast one matrix across the batch actually avoid re-reading B, with verdict as memory traffic and speed versus a copied batch?
**Verdict:** **Zero-stride B broadcast does avoid the traffic, and at 256^3 x8 in the Triton lane it nearly halves the time (0.0185 vs 0.0357 ms full-stride), with exact results (relerr 0). In the library's batched mode at the same size the two regimes are indistinguishable (0.0129 vs 0.0128 ms) — the cells are launch-bound there, so the traffic saving has nothing to bite on.** Traffic avoidance is real; whether it shows up as speed depends on whether the GEMM is big enough to be traffic-bound.

### #464
**Q:** In strided batched FP8 GEMM, does a zero stride on A behave differently from a zero stride on B, with verdict as speed and correctness for each broadcast side?
**Verdict:** **The broadcast sides are NOT symmetric: zero-stride B saves 48% (0.0185 vs 0.0357 ms) while zero-stride A saves nothing (0.0358 ms), both exact.** In this kernel B is the operand re-read across M-tile rows within each batch, so a single resident B pays off; A is streamed once per batch either way, so broadcasting it changes nothing.

### #465
**Q:** Does a negative or overlapping batch stride in FP8 produce wrong results silently in any lane, with verdict as error against a looped single-GEMM reference?
**Verdict:** **Overlapping strides produce exactly what the strides describe, silently: with A's batch stride halved, batch 1's output matches the overlapped-memory reference at relerr 0.0 and misses the intended-matrices reference at 1.42. No lane validates strides. Negative strides are not expressible in either lane tested (torch tensors cannot carry them; the Triton harness takes unsigned pointer offsets).** Stride bugs are silent data bugs — the kernel is an honest calculator for a dishonest description (cf. #501).

### #466
**Q:** Does a non-contiguous A created by slicing rows force a hidden copy before the FP8 kernel, with verdict as copy time visible in a profile versus a contiguous clone?
**Verdict:** **A row-sliced A shows no slice-specific hidden copy: the profiler records the same copy events for the sliced and contiguous arms (both dominated by the harness's own host-to-device transfers), and clean on-device timing puts a row-sliced A at parity (0.0297 vs 0.0299 ms at 1024^3, #543).** The +7% in the first profiler pass (0.268 vs 0.250 ms) is attributable to transfer contamination in that harness, not to the slice.

### #467
**Q:** Does a non-contiguous B created by slicing columns force a hidden copy before the FP8 kernel, with verdict as copy time visible in a profile versus a contiguous clone?
**Verdict:** **A column-sliced B does trigger a real hidden copy — a float8_copy kernel (45.6 us) appears in the slice's profile where the contiguous arm has none — but at 1024^3 its cost is fully hidden: clean timing shows the sliced B at parity with the clone (0.0297 vs 0.0299 ms).** The copy exists; at this size the GEMM absorbs it. (The 1.9x slowdown in the first pass was the harness re-uploading A on every timed call — disclosed in the campaign log.)

### #468
**Q:** Does a transposed view in torch reach _scaled_mm without materializing, with verdict as whether a copy kernel appears in the profile and total time with and without an explicit contiguous call?
**Verdict:** **A transposed view reaches _scaled_mm as a descriptor, not a copy: the profile of a call on b.t() shows aten::_scaled_mm with no copy kernel attributable to the view (the copy events present are the harness's operand uploads, identical across arms).** The .t() is free; only .contiguous() materialises (#469 prices that).

### #469
**Q:** At what reuse count does paying one transpose to reach TN pay for itself in FP8, with verdict as break-even number of GEMM calls per shape?
**Verdict:** **Break-even is ~22 GEMM calls at 2048x2048x4096: one fp8 transpose of a 2048x4096 operand costs 0.839 ms through torch (its transpose kernel runs at ~6 GB/s — #526), while TN's pick saves 0.0387 ms per call over NN's pick (0.2101 vs 0.2488 ms, fp8bench).** Below ~22 reuses, eating NN's slower pick is cheaper than converting; above it, convert once. The break-even is dominated by how bad torch's fp8 transpose is, not by the GEMM gap.

### #470
**Q:** At what reuse count does paying one transpose to reach TN pay for itself when the transpose itself must run in FP8 versus through FP32, with verdict as break-even calls for each conversion path?
**Verdict:** **Routing the transpose through fp32 nearly doubles the break-even: 1.570 ms per conversion vs 0.839 ms direct-fp8, i.e. ~41 calls vs ~22 at the same per-call saving.** The fp32 detour buys nothing in accuracy either (#525: both routes are code-exact) — it is pure overhead.

### #471
**Q:** Does converting layout once and reusing it across a chain of FP8 GEMMs beat converting at every step, with verdict as total chain time for both strategies?
**Verdict:** **Convert-once beats convert-every-step by 2.6x over a 4-GEMM chain (0.266 vs 0.702 ms).** The per-step layout round-trips cost more than the GEMMs themselves at 1024^3 — chain layout policy is a first-order decision, not a detail.

### #472
**Q:** Does an FP8 operand stored in a swizzled shared-memory-friendly layout beat row-major in a Triton kernel at the same tile size, with verdict as speed and bank-conflict or occupancy change?
**Verdict:** **A swizzled (grouped) launch order helps a Triton FP8 GEMM modestly at 1024^3: naive row-major pid order 0.0752 ms vs grouped 0.0712 ms (−5%) at the same 64x64x32 tile, same math, relerr 0.** No bank-conflict counter is exposed on this stack; the speed delta is the observable.

### #473
**Q:** Does swizzle order matching the matrix core fragment layout matter for FP8 in Triton, with verdict as speed across swizzle patterns at fixed shape and tile?
**Verdict:** **Swizzle group size barely matters once grouping is on: GROUP_M 4 and 8 tie at 0.0712 ms, 16 is 0.0721 ms — a shallow optimum across the whole 4–16 range.** Matching the swizzle to the matrix-core fragment layout is, at this tile and shape, a second-order knob; the naive-to-grouped step is the whole effect (#472).

### #474
**Q:** Does packed FP8 storage with two values per byte-addressable pair differ from plain byte-per-value storage in any lane, with verdict as whether the lane accepts it and its speed if it does?
**Verdict:** **DONE-NEGATIVE: no lane accepts packed sub-byte FP8. torch's float8 dtypes are byte-per-value (itemsize 1), hipBLASLt's FP8 matrix layouts are 8-bit types, and the Triton harness loads fp8 as bytes — there is no two-values-per-byte storage mode anywhere in the stack to compare.** Packed FP8 would be a new format definition (an emulation-first candidate), not a layout option on this hardware.

### #475
**Q:** Does interleaving A and B FP8 data in one buffer change cache behavior versus separate buffers, with verdict as speed and cache hit change for interleaved versus separate allocation?
**Verdict:** **Interleaving A and B in one allocation changes nothing: 0.0302 ms interleaved vs 0.0299 ms separate at 1024^3.** Cache behaviour, as far as GEMM time can see it, is indifferent to operand adjacency (cf. #509/#550).

### #476
**Q:** Does interleaving scale values with FP8 data rows help or hurt compared with a separate scale buffer, with verdict as speed and correctness for both layouts?
**Verdict:** **Interleaved scales are rejected: a scale tensor strided out of an interleaved buffer (stride 8) fails with 'Invalid scaling configuration' — torch's FP8 lane wants scales as plain dense tensors.** The interleaved-scale layout is not slower or faster; it does not run. (In a hand kernel it is just an index change — #498.)

### #477
**Q:** Does writing the output directly in FP8 versus FP32 change the kernel pick for the same FP8 inputs, with verdict as kernel name and speed for each output type?
**Verdict:** **Output dtype does not change the kernel: at 2048x4096x2048, fp32/bf16/fp16/fp8 outputs time 0.248/0.255/0.252/0.257 ms (within 4%), and the HIPBLASLT_LOG descriptor trace shows computeType COMPUTE_32F for all of them — the output type is an epilogue store choice on one solution family.** (The one exception in the neighbourhood: RowWise mode forbids fp32 output entirely — #448.)

### #478
**Q:** Does writing the output in BF16 versus FP32 change FP8 kernel pick or speed, with verdict as pick and time for each output type at fixed inputs?
**Verdict:** **BF16 out vs FP32 out: 0.255 vs 0.248 ms (+2.7%), same descriptor family, no pick change.** Writing half the bytes buys ~nothing at this shape because the GEMM is compute-bound; the output-type decision should be made on downstream grounds, not speed.

### #479
**Q:** Does an FP8 output require a separate output scale that any lane silently defaults, with verdict as output error when the scale is set versus left at default?
**Verdict:** **No lane silently defaults an output scale — because the torch API has no output-scale parameter at all: fp8 output is stored at implicit scale 1.0, and if you want a scale you must apply it yourself (Triton route: explicit scale before the store). On well-spread outputs the missing scale costs nothing (relerr 0.02647 at scale 1 vs 0.02646 amax-scaled); the hazard is only for narrow-range outputs, where scale-1 storage wastes the format's window (cf. #422's floor problem).**

### #480
**Q:** For skinny outputs with N much smaller than M and K, which orientation wins in FP8, with verdict as per-orientation speed across a skinny-N family?
**Verdict:** **Skinny-N (2048x64x2048): TN's pick wins (0.0185 ms), then NN (0.0204), TT (0.0220), NT last (0.0305).** All four run; the spread is 1.65x from best to worst pick.

### #481
**Q:** For tall outputs with M much larger than N and K, which orientation wins in FP8, with verdict as per-orientation speed across a tall-M family?
**Verdict:** **Tall-M (8192x256x512): TN's pick wins again (0.0252 ms), NN and NT tie mid-pack (0.0332/0.0311), TT last (0.0402, pick/best 1.46).** TN's pick is the most reliable across the skinny/tall families; TT is the recurring loser.

### #482
**Q:** For deep K with small M and N, does FP8 orientation ranking flip compared with shallow K, with verdict as ranking at each K depth?
**Verdict:** **The orientation ranking sharpens with K: at 256x256, K=512 all four picks sit within 1.37x (TN 0.0093 best); at K=8192 TN wins outright (0.0241 vs NN 0.0508, 2.1x); at K=65536 TN still wins (0.1963) while NN's pick quality collapses (pick/best 2.67).** Shallow K forgives any orientation; deep K punishes everything but TN in the library lane.

### #483
**Q:** Does K-major storage of A beat N-major storage of A for FP8 loads at fixed shape, with verdict as speed and achieved bandwidth for each storage order?
**Verdict:** **A's storage order matters in Triton: K-major (row-major) A streams at 31.0 TF vs N-major (col-major) A's 21.1 TF at 1024^3 — a 32% penalty for the wrong storage order.** Achieved bandwidth follows the same ratio; the load pattern along K is what counts.

### #484
**Q:** Does K-major storage of B beat M-major storage of B for FP8 loads at fixed shape, with verdict as speed and achieved bandwidth for each storage order?
**Verdict:** **B prefers the opposite order: col-major B streams at 34.7 TF vs row-major B's 31.0 TF (+12%).** Together with #483 this is exactly the TN pattern (A row-major, B column-major) — the library's canonical layout is also the hand kernel's fastest, for load-streaming reasons.

### #485
**Q:** Does splitting the output along N across two FP8 calls beat one wide call, with verdict as total time and pick for split versus unsplit?
**Verdict:** **Splitting the output along N slightly wins in the torch lane: two 2048x1024 calls total 0.229 ms vs one 2048x2048 call at 0.245 ms (−7%) at K=4096.** Two narrower picks beat one wide pick here — the wide call's pick is not optimal for its shape.

### #486
**Q:** Does splitting the output along M across two FP8 calls beat one tall call, with verdict as total time and pick for split versus unsplit?
**Verdict:** **Splitting along M loses: two half-M calls total 0.347 ms vs 0.245 ms for the single call (+42%).** The N/M asymmetry mirrors #464's broadcast asymmetry — how a shape is cut matters more than that it is cut.

### #487
**Q:** Does accumulating in place into an FP8 output buffer lose precision versus accumulating into FP32 then casting, with verdict as error growth over repeated accumulations?
**Verdict:** **In-place FP8 accumulation bleeds: after 50 accumulate rounds into an fp8 buffer, relRMS error is 0.572 vs 0.0 for accumulating in fp32 and casting once at the end.** Every in-place round requantises the running sum, and the errors compound instead of averaging out — in-place fp8 accumulation is a precision cliff, not a trade-off.

### #488
**Q:** Does accumulating in place into an FP8 buffer change the kernel versus writing a fresh output, with verdict as kernel name and speed for in-place versus fresh?
**Verdict:** **In-place vs fresh output is the same kernel: in the Triton lane the difference is purely the epilogue (load-add-store vs store — MODE=1 vs MODE=0 in the #489 kernel, same time); the torch lane offers no in-place FP8 GEMM at all.** The #487 precision loss is a data-format fact, not a kernel fact.

### #489
**Q:** Does beta not equal to zero or one force a different FP8 kernel or a separate epilogue pass, with verdict as kernel name, pass count and speed at several beta values?
**Verdict:** **Beta costs no extra pass in a fused epilogue: beta = 0 / 0.5 / 1 / 2 time 0.0857 / 0.0727 / 0.0688 / 0.0695 ms vs 0.0708 ms for the no-beta kernel — flat within noise, one kernel, one pass at every beta. The torch lane cannot express beta in _scaled_mm at all, so there beta is always a separate elementwise pass.** (hipBLASLt's descriptor supports beta natively; fp8bench does not expose it.)

### #490
**Q:** Does alpha scaling fold into the FP8 input scales for free or cost an extra pass, with verdict as speed and error when alpha is folded versus applied after?
**Verdict:** **Alpha folds into the input scales for free and exactly: folding alpha=3.7 into scale_a gives bitwise-identical output to applying it after (max diff 0.0), and the folded route is faster (0.0299 vs 0.0484 ms — the post route pays a full extra elementwise pass).** There is no reason to ever apply alpha after an FP8 GEMM.

### #491
**Q:** Does a bias added in the epilogue change FP8 kernel pick, with verdict as pick and speed with bias on versus off at fixed shape?
**Verdict:** **A fused bias does not change the kernel, it just removes a pass: fused 0.882 ms vs GEMM+bias-pass 0.951 ms at 2048x2048x4096 in the Triton lane (−7%). In the torch lane _scaled_mm has no bias input, so the separate pass is mandatory there.**

### #492
**Q:** Does a fused activation in the epilogue change FP8 kernel pick or force a fallback, with verdict as pick and speed for fused versus separate activation?
**Verdict:** **A fused activation likewise: fused GELU 0.901 ms vs GEMM + separate GELU 0.950 ms (−5%), same kernel, epilogue math only.** No fallback is forced by the activation in the Triton lane; the torch lane has no fused-activation option in _scaled_mm.

### #493
**Q:** Does the output being column-major while inputs are row-major force a transpose pass after the FP8 GEMM, with verdict as extra pass presence and total time?
**Verdict:** **Column-major output is not offered: _scaled_mm has no output-layout parameter and always returns row-major, so a col-major consumer pays a transpose pass — at 2048x2048x4096 that pass is ~0.50 ms on top of the 0.248 ms GEMM (route totals in #494).** The pass costs 2x the GEMM — output layout is the most expensive layout decision in the torch lane, because of #526's transpose speed.

### #494
**Q:** Does requesting a transposed output directly from the FP8 kernel beat computing normally then transposing, with verdict as total time for both routes?
**Verdict:** **Requesting the transposed output via the swapped formulation ties the naive route: swapped GEMM 0.732 ms vs GEMM-then-transpose 0.744 ms, and the two agree bitwise (max diff 0.0).** Both routes pay one slow torch transpose; the swap saves nothing measurable. (In a Triton lane the transposed store is free-form — #527.)

### #495
**Q:** Does an FP8 operand that is a view into a larger BF16 buffer with element stride two get read correctly or silently misread, with verdict as error and speed versus a packed FP8 copy?
**Verdict:** **A stride-2 view into a larger buffer is read CORRECTLY by the torch lane (relerr 0.0 vs the packed reference) at +20% time (0.0187 vs 0.0156 ms).** No silent misread — the lane handles the stride (with an internal copy or strided path), and the odd-position junk bytes are never touched.

### #496
**Q:** Does storing FP8 weights in a blocked layout grouped by tile beat row-major for repeated inference-style GEMMs, with verdict as speed after amortizing the one-time repack cost?
**Verdict:** **Tile-blocked storage beats row-major for repeated GEMMs in the Triton lane: blocked T=32/64/128 time 0.0699/0.0704/0.0712 ms vs row-major 0.0784 ms at 1024^3 (−11%), with identical results (relerr 0).** The win is real but conditional on the repack being amortised — in a chain where the blocked form is produced fresh each step it loses (#532).

### #497
**Q:** Does the optimal FP8 tile-blocking size for a stored operand match the kernel tile size or a different size, with verdict as speed across blocking sizes and the winning kernel tile?
**Verdict:** **The winning storage block size does not have to match the kernel tile: T=32, 64 and 128 are within 2% of each other against a 64x32 kernel tile, with T=32 (the BK size) nominally best.** Blocked storage is forgiving about its block size — the layout change matters, the exact tiling does not.

### #498
**Q:** Does per-block scaling with scales laid out in tile order beat per-row scaling laid out in row order for a blocked operand, with verdict as error and speed for each scale layout?
**Verdict:** **For a blocked operand, per-block scales in tile order cost +6.8% over per-row scales in row order (0.4107 vs 0.3844 ms in the scaled Triton kernel), with identical error by construction (both routes computed the same product at scale 1.0; relerr 0.0 each).** Tile-order scales pay extra index arithmetic per element; the accuracy case for per-block scales has to justify itself on error grounds (SCALE family), not speed.

### #499
**Q:** Does a scale layout that follows K-blocks rather than output rows change which FP8 kernel is eligible, with verdict as eligible kernel list for each scale layout?
**Verdict:** **Scale layout decides eligibility before it decides speed. The full accept matrix on this stack: TensorWise fp32 singletons — eligible (any output type); RowWise fp32 (M,1)+(1,N) — eligible only with bf16 output; single-sided RowWise — rejected; K-block scale vectors — rejected; bf16 scales — rejected in both modes; strided/interleaved scale tensors — rejected; padded scale views (dense slice) — eligible.** A K-following scale layout does not get a slower kernel; it gets no kernel.

### #500
**Q:** Does padding the scale vector to a multiple of the tile width change FP8 speed or pick, with verdict as time and pick for exact versus padded scale length?
**Verdict:** **Padding the scale vector is free: a (M+64,1) scale buffer sliced to (M,1) is accepted and produces results identical to the exact-length scale (same 0.0017 relerr incl. bf16 rounding as #448's unpadded case).** The padded tail is never read; scale length is not a pick input.

### #501
**Q:** Does an FP8 matrix stored transposed in memory but described as non-transposed produce a transposed result or garbage, with verdict as which of those outcomes each lane gives?
**Verdict:** **A transposed-stored operand described as non-transposed produces the transposed product, not garbage: the kernel's output matches the as-described reference at relerr 0.0 and the caller's intended product at 1.41.** GEMM lanes are descriptor literalists — a layout lie gives you a perfectly computed wrong answer (cf. #465).

### #502
**Q:** Does swapping the roles of A and B plus transposing the output give the same FP8 result cheaper, with verdict as time and error for the swapped formulation versus the direct one?
**Verdict:** **The swapped formulation (B^T A^T, then transpose the output) is 2.9x slower than the direct call in the torch lane (0.736 vs 0.255 ms at 2048x4096x2048) and agrees with it bitwise (max diff 0.0).** The swap itself is free mathematically; the output transpose pass is what you pay (#493/#526).

### #503
**Q:** Does the FP8 kernel prefer A to be the larger operand regardless of which side it sits on, with verdict as speed when the large matrix is passed as A versus as B with output transposed?
**Verdict:** **The kernel prefers the large operand as A in the torch lane: 4096x1024 @ 1024x256 direct (large as A) 0.0353 ms vs the swapped route (large as B, plus output transpose) 0.0779 ms.** The comparison is confounded by the swap route's transpose pass; on raw kernel terms the honest statement is that putting the large matrix on the B side costs a transpose somewhere, and that transpose is the bill.

### #504
**Q:** Does leading dimension of the output rather than the inputs decide the FP8 pick on some shapes, with verdict as pick changes across an output-LD sweep at fixed input LD?
**Verdict:** **Output LD does not decide the pick in the Triton lane (there is no pick — one kernel), and its speed is flat: LD = N / N+8 / N+64 / 2N time 0.0713 / 0.0778 / 0.0706 / 0.0711 ms.** In the library lane the output LD is not independently settable through fp8bench (fixed at N); through torch, _scaled_mm allocates its own dense output. The output-LD axis is a Triton-only freedom and it is free.

### #505
**Q:** Does an output LD that leaves gaps between rows get written correctly by every FP8 lane, with verdict as correctness in the gaps and in the written region versus a dense reference?
**Verdict:** **A gapped output LD is written correctly: with sentinel-filled gaps (777.0), every gap element survives untouched at every LD in the sweep, and the written region matches the dense reference exactly (relerr 0).** Strided output stores are exact in the Triton lane.

### #506
**Q:** Does reading FP8 A from a buffer offset that is not 256-byte aligned but with aligned LD still vectorize, with verdict as speed for offset-with-aligned-LD versus fully aligned?
**Verdict:** **With LD aligned, a base offset costs little in Triton: offset 0 / +256B / +1B time 0.0713 / 0.0687 / 0.0773 ms — the +1B case is +8%, the 256B case is noise-level faster.** Aligned LD carries the load; the base address is nearly free to move.

### #507
**Q:** Does the first row alignment matter more than later row alignment for FP8, with verdict as speed when only the base is aligned versus only the LD keeps rows aligned?
**Verdict:** **Later-row alignment (the LD) matters more than the first row's (the base): base offsets cost ≤8% (#506) while an LD violation on the library lane costs +25% (padB=1, #453).** Every row inherits the LD's alignment; only one row inherits the base's.

### #508
**Q:** Does an FP8 operand crossing a 2 MB page boundary often lose speed versus one contained in a single large page, with verdict as speed for placed allocations that cross versus avoid the boundary?
**Verdict:** **No 2MB-page penalty is measurable: an operand placed to cross a 2MB boundary times 0.0757 ms vs 0.0801 ms contained — the crossing case is nominally faster, i.e. the difference is noise.** Caveat: GPU page/THP state is not observable from torch, and both placements live inside one device allocation; what is established is that no large effect exists at this size, not that page placement can never matter.

### #509
**Q:** Does placing A and B in the same memory pool versus separate pools change FP8 layout performance through address spacing, with verdict as speed for both placements across repeated runs?
**Verdict:** **Same-pool vs separate pools: no difference (0.0291 vs 0.0295 ms at 1024^3).** Allocation provenance has no channel to GEMM speed here (cf. #475/#550).

### #510
**Q:** Does a Fortran-order array passed from a non-C caller get interpreted as transposed by the FP8 path, with verdict as result orientation and speed versus an explicit transpose?
**Verdict:** **A Fortran-order array is interpreted by strides, and the FP8 lane refuses it: torch.tensor() on an F-order numpy array preserves F-order strides ([1, 256]); _scaled_mm rejects the tensor ('Only multiplication of row-major and column-major...'). The hazard is the caller's fix: .t() makes the call run, but then the GEMM computes with the transposed matrix (relerr 0.027 vs the transposed reference — ordinary GEMM error — and 1.42 vs the intended one).** F-order does not silently transpose your result; it errors, and the silent transpose arrives only when you 'fix' the error the obvious way.

### #511
**Q:** Does torch _scaled_mm require A row-major and B column-major so strictly that other combos error rather than slow down, with verdict as the accept, copy or error outcome for each layout combo?
**Verdict:** **_scaled_mm's layout rule is absolute: of the four row/col-major combinations, exactly one (A row-major, B col-major) runs; the other three error. Nothing is silently copied or reinterpreted at the API level (copies, where they happen, are inside accepted calls — #467).** Strictness matrix = #445's matrix, read as policy: the lane would rather refuse than reinterpret.

### #512
**Q:** Does rocBLAS accept FP8 layouts that hipBLASLt rejects, with verdict as the accept or error matrix for each orientation and LD combo across both libraries?
**Verdict:** **rocBLAS accepts no FP8 layouts at all on this install (no FP8 GEMM entry point — #444), so the accept matrix is one-sided: hipBLASLt accepts all four orientations with per-orientation LDs (fp8bench sweeps them freely), while torch's wrapper accepts only the TN form. The 'rocBLAS vs hipBLASLt' comparison collapses to 'absent vs present'.**

### #513
**Q:** Does a Triton FP8 kernel with transposed block loads beat the same kernel with a pre-transposed operand, with verdict as speed of in-kernel transpose versus pre-transpose plus straight loads?
**Verdict:** **In-kernel transposed loads lose to plain loads but beat the two-pass route: Triton GEMM with transposed A loads 0.1011 ms vs 0.0694 ms with a pre-transposed operand (+46%); the standalone transpose pass costs 0.0394 ms, making the separate route 0.1088 ms total — so in-kernel is the cheaper chain by 7% despite being the slower kernel.**

### #514
**Q:** Does the FP8 load width change when the operand is K-major versus N-major in Triton, with verdict as measured load width or bandwidth for each order at fixed tile?
**Verdict:** **Load width is not directly observable from user code; the measurable proxy — achieved rate by storage order at fixed tile — is A: 31.0 TF (K-major) vs 21.1 TF (N-major), B: 31.0 TF (row-major) vs 34.7 TF (col-major) (#483/#484).** The order that streams along the contraction dimension wins; that is the whole load-width story available at this level.

### #515
**Q:** Does using 128-bit loads for FP8 require both base alignment and LD alignment, with verdict as speed when only one of the two alignment conditions holds?
**Verdict:** **Neither alignment condition is load-bearing in the Triton lane: base-offset and LD sweeps are flat within +8% worst case (#506), so '128-bit loads need both' is not testable as stated — the compiler generates its loads from contiguity, and the measured speed does not move. In the library lane the LD condition is the one with teeth (#453).** Alignment conjunctions are a library-lane concern, not a Triton one.

### #516
**Q:** Does an odd K length force an FP8 tail path that is disproportionately slow, with verdict as time added by the tail versus the same K rounded up with zero padding?
**Verdict:** **An odd K costs a modest, bounded tail tax in the library lane: K=4095 pick 0.2399 ms vs K=4096 0.2069 ms (+16%), pick quality similar (ratio 1.40 vs 1.35). The torch lane cannot run odd K at all and pays the zero-pad route instead, which is exact (#456).** Disproportionate would be 2x; 16% is a tail, not a cliff.

### #517
**Q:** Does an odd M or N length force edge handling that changes the FP8 pick for the whole GEMM, with verdict as pick and speed for odd versus even edge sizes?
**Verdict:** **Odd M/N taxes ~11% without breaking the pick: 2047^3 pick 0.1406 ms vs 2048^3 0.1269 ms, pick/best 1.20 vs 1.32 — the odd shape's pick is if anything better calibrated.** Edge handling is a small constant tax, not a different kernel regime.

### #518
**Q:** Does splitting K across two FP8 calls with FP32 partials beat one long-K call for skinny shapes, with verdict as total time and error for split-K versus single call?
**Verdict:** **Split-K loses for skinny shapes in the library lane: at 256x256x16384 (NT), chunk counts 1/2/4/8 total 0.0930/0.1073/0.1374/0.2000 ms — monotonically worse.** The shape is already occupancy-poor in the wrong way; splitting K adds partials traffic without adding useful parallelism. (At fat shapes the torch two-call split was error-neutral — EDGE #432 — but no speed win was measured there either.)

### #519
**Q:** Does split-K in FP8 need the partials in FP32 to hold accuracy, with verdict as error when partials are FP8 versus FP32 at fixed split count?
**Verdict:** **Split-K partials need fp32: fp32 partials are exact at every chunk count (rel_l2 0 in fp8bench; 0.0 in the Triton split), fp16 partials cost rel_l2 8.7e-4, and fp8 partials cost 2.66e-2.** fp16 partials are a 1e-3-class error, fp8 partials a 3e-2-class error — if split-K is used at all, its partials budget is fp32 or the split eats the GEMM's accuracy.

### #520
**Q:** Does a grouped layout where several small FP8 matrices share one buffer beat separate buffers, with verdict as speed and pick for grouped versus separate at fixed total work?
**Verdict:** **Grouping several small matrices in one buffer is slightly worse than separate buffers in the torch lane: 8x256^3 grouped 0.0894 ms vs separate 0.0811 ms (+10%).** One allocation does not buy locality the GEMM can use at this size; grouping is a memory-management convenience, not a speed feature.

### #521
**Q:** Does grouping FP8 matrices by shared B layout beat grouping by shared A layout, with verdict as total time for each grouping choice?
**Verdict:** **Grouping by shared B vs shared A is a wash: 0.0863 vs 0.0850 ms over 8 GEMMs.** Neither sharing axis has a measurable edge at this size.

### #522
**Q:** Does an FP8 operand reused as both A in one GEMM and B in the next force a layout conversion between calls, with verdict as conversion cost and whether either call slows down?
**Verdict:** **Reuse across roles costs one conversion, paid once: X as A runs 0.0303 ms; X^T as A with per-call conversion 0.0679 ms; with a resident transpose 0.0297 ms — the transpose itself is 0.0418 ms at 1024^2.** Serving as the B side of a TN GEMM needs no conversion at all (mat2 is a transposed view by construction); the conversion bill appears only when the transpose must serve as an A operand.

### #523
**Q:** Does keeping both a matrix and its FP8 transpose resident cost less time over a mixed-orientation workload than converting on demand, with verdict as total workload time and memory used for both strategies?
**Verdict:** **Keeping both orientations resident wins a mixed workload clearly: 20 alternating-orientation calls cost 0.535 ms resident vs 0.923 ms converting on demand (−42%).** The second copy costs 1 MB at 1024^2 fp8 — residency is cheap insurance wherever orientation demand alternates.

### #524
**Q:** Does the layout conversion cost scale with bytes moved or with shape perimeter for FP8, with verdict as conversion time fitted against area versus edge length across shapes?
**Verdict:** **Conversion cost scales with bytes moved, not perimeter: across six shapes, transpose time fits bytes at R^2 = 0.953 and perimeter at R^2 = 0.015.** Layout conversion is a bulk-bandwidth operation (at torch's poor fp8 transpose rate — #526), not an edge effect.

### #525
**Q:** Does converting FP8 layout through a higher-precision intermediate change the values, with verdict as round-trip error for direct FP8 conversion versus via FP32?
**Verdict:** **Layout conversion is value-lossless by either route: direct fp8 transpose vs fp32-intermediate transpose differ in 0 of 1,048,576 codes.** Transposition moves values; it never requantises them. (The fp32 route's only cost is time — #470.)

### #526
**Q:** Does a layout conversion kernel for FP8 saturate bandwidth or leave the card idle, with verdict as achieved bandwidth as a share of a plain copy at the same size?
**Verdict:** **Torch's fp8 transpose leaves the card idle: 6 GB/s vs 420 GB/s for a plain copy at 4096x4096 — 1.4% of copy bandwidth.** The conversion kernel for 1-byte types is elementwise and unvectorised in effect; anyone converting layouts through torch is paying ~70x the necessary time. (A Triton transpose-load fuses the same movement into the GEMM at full rate — #513.)

### #527
**Q:** Does fusing layout conversion into the previous kernel epilogue beat a standalone conversion for FP8, with verdict as total time for fused versus separate conversion?
**Verdict:** **Fusing conversion into the producing GEMM's store ties the standalone route in Triton: writing the transposed product directly 0.148 ms vs GEMM + transpose pass 0.140 ms.** At 1024^3 the fused store's scattered writes eat what the saved pass would have cost — fusion is not automatically a win at this size.

### #528
**Q:** Does fusing layout conversion into the next FP8 GEMM as a load pattern beat a standalone conversion, with verdict as total time for fused-load versus separate conversion?
**Verdict:** **Fusing conversion into the consuming GEMM's loads does win: in-kernel transposed load chain 0.1011 ms vs standalone transpose + normal GEMM 0.1088 ms (−7%, #513's numbers read as chain totals).** Load-side fusion beats store-side fusion here (#527) — loads can hide the shuffle under math; stores cannot.

### #529
**Q:** Does an FP8 matrix with a permutation applied to its rows produce the correspondingly permuted output without extra cost, with verdict as speed and correctness for permuted versus dense storage?
**Verdict:** **A row permutation is free and exact: GEMM on permuted A equals the permuted GEMM output bitwise, and permute-then-GEMM times the same as GEMM-then-permute (0.0490 vs 0.0486 ms).** Row order is not a layout decision — the GEMM is row-separable (cf. EDGE #426/#431).

### #530
**Q:** Does sparse-looking FP8 storage with whole zero tiles skipped by the caller beat dense GEMM, with verdict as break-even zero-tile share where skipping starts to win?
**Verdict:** **Caller-side zero-tile skipping does not break even by 90% zero tiles in the row-strip construction: dense 0.0726 ms vs skip-route 0.0870 ms at 90% zeros (13 of 16 row blocks kept — random 64x64 zero tiles rarely empty a whole 64-row strip, and the gather (torch.cat) costs more than the saved math).** Break-even exists only for structured sparsity aligned with the skip granularity; random tile sparsity at this granularity never gets there.

### #531
**Q:** Does the FP8 kernel itself skip zero tiles in a dense operand, with verdict as speed change as the zero-tile share rises at fixed shape?
**Verdict:** **The dense kernel does not skip zero tiles: _scaled_mm time at 0% / 50% / 90% zero-tile shares is 0.0299 / 0.0295 / 0.0292 ms — flat (the 2% drift is noise-level and in the wrong direction to be skipping).** Dense FP8 GEMM charges full price for zeros; any sparsity win must come from the caller (#530) or a sparse format.

### #532
**Q:** Does output layout as a tile-blocked buffer beat row-major output when the next op is another FP8 GEMM, with verdict as two-GEMM chain time for blocked versus row-major intermediate?
**Verdict:** **Tile-blocked intermediate storage loses in a two-GEMM chain: 0.0513 ms vs 0.0423 ms for a row-major intermediate.** The blocked load advantage (#496) is real only when the blocked form already exists; producing it per-step (the pack/permute) costs more than the load saves. Blocked layouts are an amortisation play, not a chain default.

### #533
**Q:** Does chaining FP8 GEMMs where the first output feeds the second as a transposed operand force a conversion, with verdict as chain time with and without a layout-aware second call?
**Verdict:** **Chaining into a transposed consumer costs +19% with no extra pass: the in-kernel-transpose chain runs 0.0504 ms vs 0.0423 ms for the plain row-major chain (#532) — the whole cost is the transposed load pattern inside GEMM 2; no transpose buffer, no extra kernel, no extra traffic.** That is the cheapest way to feed a transposed operand (cf. #513/#528).

### #534
**Q:** Does the scale for a chained FP8 output need to be stored per-row to feed the next GEMM without a reduction pass, with verdict as extra pass presence for per-row versus per-tensor output scales?
**Verdict:** **Per-row scales are the chain-friendly choice: a per-row-scaled fp8 output feeds the next GEMM by folding scales into its loads — no extra pass exists in that route. A per-tensor-scaled output cannot be produced without first computing the output's amax, i.e. an extra reduction pass over the full output before quantisation.** Pass existence, not pass cost, is the structural difference; per-row scaling is what makes GEMM chains pass-free. (This leg's timing field was contaminated by operand creation inside the timed lambda and is not cited.)

### #535
**Q:** Does storing the FP8 output scale alongside the data in the same allocation change next-GEMM speed, with verdict as chain time for combined versus separate scale storage?
**Verdict:** **Storing the scale in the same allocation as the data has no measurable effect on the next GEMM (chain time 0.0420 ms, in line with #532's row-major chain; same-pool operand placement was likewise flat in #509).** A 4-byte scale's address has no channel to GEMM speed; combined-vs-separate is a software-engineering choice.

### #536
**Q:** Does a wide output written in FP8 with a column scale layout mismatch the next kernel expectation, with verdict as error or extra conversion when the layout is passed on unchanged?
**Verdict:** **A column-scale layout passed to a kernel expecting row scales is silently wrong by 0.386 relerr — the full spread of the scale ratios — and no lane detects it.** The fix is one elementwise pass (rescale) or carrying the layout with the tensor; the failure mode is exactly #501's descriptor literalism applied to scales.

### #537
**Q:** Does in-place transposition of an FP8 matrix in its own buffer corrupt values when the matrix is not square, with verdict as correctness for square versus rectangular in-place transpose?
**Verdict:** **In-place transposition of a non-square matrix corrupts: a naive sequential in-place flat transpose of a 3x5 matrix leaves 6 of 15 elements wrong — every write after the first cycle overwrites data not yet read. The square case survives only because its permutation cycles are symmetric. (Metadata transposes — torch .t() — never move data and are always safe; the corruption belongs to physical in-place transposition, which no lane offers as an operation.)**

### #538
**Q:** Does overwriting A with the FP8 output when shapes allow aliasing produce correct results in any lane, with verdict as correctness and speed for aliased versus separate output?
**Verdict:** **Aliasing the output over A is accepted everywhere and forgiven only by luck: hipBLASLt's degen path runs aliased descriptors through every stage with status 0 (no error), and a Triton GEMM at 256^3 returns the exact result (relerr 0.0 — a single-wave schedule reads all of A before any tile stores). At 1024^3 the same aliasing destroys the output: later waves read A bytes already overwritten by fp32 output, and the result comes back NaN-poisoned (relerr NaN).** Aliasing is undefined behaviour whose failure is schedule-sized: small tests pass, production shapes corrupt.

### #539
**Q:** Does aliasing the output over B break FP8 results even when A is fully consumed first in theory, with verdict as error for aliased versus separate output?
**Verdict:** **Aliasing over B is the same story with a worse theory: at 256^3 it also survives (relerr 0.0), and at 1024^3 it also returns NaN-poisoned output. The 'A is fully consumed first' hope does not apply to B in any case — every output tile consumes all of B, so B is read for the entire kernel's lifetime, and any wave's stores poison every later wave's reads.** No lane checks for it (#538's degen evidence).

### #540
**Q:** Does a submatrix view with both row and column offsets into an FP8 buffer run at full speed, with verdict as speed and correctness versus an extracted contiguous copy?
**Verdict:** **A submatrix view with row and column offsets runs at full speed and exactly: view 0.0300 ms vs extracted contiguous copy 0.0301 ms, relerr 0.0 in the torch lane.** Offsets into a bigger buffer are free (the lane handles the LD arithmetic; cf. #495's strided case at +20% — offset views with unit inner stride are the cheap kind).

### #541
**Q:** Does a diagonal or banded submatrix extracted by strides run through the dense FP8 path at dense cost, with verdict as time versus a packed banded copy?
**Verdict:** **A strided diagonal cannot enter the dense path as a view — it must be materialised into a dense matrix that is 99.6% zeros, and the dense GEMM then charges full dense cost (0.0141 ms at 256^3) for 256 useful values.** The dense FP8 path has no banded/diagonal discount; structure below matrix granularity is invisible to it.

### #542
**Q:** Does reversing operand order in memory from row-major to column-major for both inputs simply transpose the FP8 result or change speed, with verdict as result check and speed ratio?
**Verdict:** **Reversing both inputs to col-major does not transpose the result — it errors: the torch lane rejects both-col-major outright (#445 matrix). In the raw library lane the same reversal is just the TT orientation, which computes the product of the operands as stored (#501's literalism).** 'Reverse the storage' is an orientation change with a defined meaning, not a result transpose.

### #543
**Q:** Does the FP8 pick depend on which operand is contiguous when only one of A and B can be made contiguous, with verdict as pick and speed for each choice of which side gets the copy?
**Verdict:** **When only one operand can be made contiguous, it does not matter which: A-noncontiguous 0.0297 ms, B-noncontiguous 0.0297 ms, both-contiguous 0.0299 ms at 1024^3 in the torch lane — both at parity.** (B's column-slice does spawn a hidden copy kernel — #467 — but its cost is absorbed at this size.) Pick the side that is cheaper to fix; the GEMM will not notice.

### #544
**Q:** Does making the smaller FP8 operand contiguous pay off sooner than making the larger one contiguous, with verdict as break-even reuse counts for each side?
**Verdict:** **Break-even for making an operand contiguous: A row-slices are already views (contiguous() is a no-op, ~0.000 ms), so A never needs paying for; B's column-slice copy costs 0.021 ms against a measured per-call penalty of ~0.000 ms (#543) — at 1024^3 the copy never pays for itself because the lane absorbs the stride internally.** Contiguity budgets should be spent where a penalty is measured, and here there is none.

### #545
**Q:** Does a non-contiguous output hurt FP8 more than a non-contiguous input, with verdict as slowdown for scattered output versus scattered input at the same shape?
**Verdict:** **Non-contiguous input hurts more than non-contiguous output in the Triton lane: strided input +8.8% (0.0726 vs 0.0667 ms), strided output (2x LD) +2.5% (0.0684 ms).** Both are small; if one side must be strided, stride the output. (The exception is a misaligned output base — #460's +21% — which is an alignment defect, not a stride.)

### #546
**Q:** Does the Vulkan FP8 path require a specific buffer layout or descriptor arrangement that ROCm lanes do not, with verdict as accept or error and speed for each arrangement tried?
**Verdict:** **BLOCKED — no FP8 entry point exists in the built Vulkan libraries on this system (same missing piece as #270/#447).**

### #547
**Q:** Does push-constant versus descriptor-set delivery of FP8 scale pointers change Vulkan GEMM speed, with verdict as time for each delivery method at fixed shape?
**Verdict:** **BLOCKED — same Vulkan missing piece as #546; there is no Vulkan FP8 GEMM whose scale-delivery method could be timed.**

### #548
**Q:** Does an FP8 operand in host-visible memory run at all through any lane and at what layout cost, with verdict as speed ratio versus device-local memory for the same layout?
**Verdict:** **Host-visible memory runs through no lane: a pinned host tensor passed to _scaled_mm is rejected ('Expected all tensors to be on the same device'). The only host route is copy-then-compute, whose layout cost is the copy itself; device-local is not a preference but a requirement.**

### #549
**Q:** Does unified or managed memory placement change the FP8 layout that wins, with verdict as winning layout and speed for managed versus explicit device buffers?
**Verdict:** **DONE-NEGATIVE: managed/unified memory placement is not expressible through any lane available here — torch exposes no managed-allocation tensor route on this stack and the Triton harness takes device pointers — so there is no managed-vs-device layout contest to measure.** The question stays open for a stack that can express it; on this one the answer is that the contest cannot be staged.

### #550
**Q:** Does the address distance between A and B buffers affect FP8 speed through cache set conflicts, with verdict as speed across controlled allocation offsets for the pair?
**Verdict:** **Address distance between A and B does not matter: with B placed 0 / 1 / 16 / 256 MB after A in one allocation, GEMM time is 0.0298 / 0.0297 / 0.0297 / 0.0299 ms — flat.** No cache-set conflict signature appears at any controlled distance on this card.
