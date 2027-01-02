# AnyChip wave 4 — #5 Block-sparse (Dec 31, 2026)

**Verdict: RAN / DEAD on this stack — torch 2.11 ROCm has no working block-sparse GEMM path, and hand-rolled block emulation loses to dense by 13–89×. Block-sparsity is not a usable axis on the ROCm lane today.** Raw: PC ~/wave4-results-g3/results.jsonl (phase p5) + ~/wave4-results-g3b (BSR attempt).

## Evidence
- Library path: `Tensor.to_sparse_bsr` exists, but `torch.mm` with a BSR operand fails — "addmm: computation on CUDA is not implemented for Strided + Strided @ SparseBsr" (ROCm build). There is no hipBLASLt block-sparse entry point exposed through torch either.
- Emulation (split B into 32-row blocks, GEMM the kept blocks, scatter-add): at keep-fractions 0.5 / 0.25 / 0.125 / 0.0625 the emulation ran 89× / 49× / 28× / 19× SLOWER than dense at 1024×4096×4096, and 74× / 37× / 22× / 13× slower at 4096³. Even discarding 15/16 of the matrix, the gather + many-small-GEMM structure (see #20: ~7–9 µs CPU per GEMM launch) cannot beat one dense hipBLASLt call.

## Bottom line
Consistent with the Vulkan lane's earlier closure of 2:4 sparsity (0.52× vs the 1.5× bar): on Cory's cards, sparsity keeps failing to pay outside of marketing. Dense + the pick fixes (#34/#46) is where the time is. Revisit only if a library block-sparse path actually ships for gfx1201.
