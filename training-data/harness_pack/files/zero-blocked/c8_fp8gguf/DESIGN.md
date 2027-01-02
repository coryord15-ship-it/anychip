# Build C8 — an FP8 GGUF type for the house llama.cpp tree (frees #1708)

**Zero-blocked build, Jan 1, 2027 — design + reference, sized honestly.**

## What #1708 asks

Does a native FP8 GGUF weight type beat the Q8_0-dequant path at equal
storage on the real model? Every other FP8 question in the campaign could
be answered in torch; this one lives inside llama.cpp's type system, and
no FP8 GGUF type exists. This build delivers the design, a compiled
reference implementation of the proposed block format, and a patch
skeleton. It does NOT deliver the integrated type — see the size section.

## Proposed type: F8E4M3 / F8E5M2 (block = 32 weights)

```
struct block_f8_e4m3 { ggml_half d; uint8_t qs[32]; }  // 34 B / 32 w = 8.5 bpw raw
```
Wait — honesty on size: a per-block FP16 scale makes this 8.5 bits per
weight, WORSE than Q8_0's 8.5 (32×8 + 16 = 272 bits / 32 = 8.5). The
campaign's own scale evidence says per-tensor scales cost nothing in
GEMM error vs per-row/block (Hammer scale leg), so the competitive
layout is **per-tensor scale in the tensor header extras** — but GGUF
types are block-self-contained by design. The design therefore proposes
block=256 with one FP16 scale (2056 bits / 256 = 8.03 bpw), matching how
Q4_K uses super-blocks, with the reference implementation below using
block=256. If review prefers block=32, the type still works at 8.5 bpw
and the comparison against Q8_0 becomes scale-granularity-only.

## Touchpoints in the house tree (~/wave4-llama)

1. `ggml/include/ggml.h` — new enum values GGML_TYPE_F8E4M3 / F8E5M2,
   type names, block size constants.
2. `ggml/src/ggml.c` — type traits table (block_size, type_size,
   is_quantized), type name strings.
3. `ggml/src/ggml-quants.{c,h}` — quantize_row / dequantize_row for both
   formats (reference implementations below are written to drop in).
4. Backend op support — CPU dequant-to-F32 path first (correctness),
   then the Vulkan/HIP vec-dot paths (performance; the actual question
   #1708 asks needs at least the CPU path vs Q8_0's CPU path, and the
   campaign's Vulkan harness experience says the shader leg is a
   second, separate piece of work).
5. `convert_hf_to_gguf.py` + `llama-quantize` — accept the new type
   names so a real checkpoint can be written in it.
6. `gguf-py` type table — Python-side mirror.

## Finding from the reference build (Jan 1, 2027)

The first self-test run caught a real design constraint: for E5M2, the
block scale amax/57344 is small enough to land in FP16's *subnormal*
range, and a naive float→half conversion that flushes subnormals sends
the scale to 0 — the whole block silently zeroes (rel-L2 was exactly
1.00000 before the fix). Any FP16-scale FP8 block format must use a
subnormal-correct scale conversion, or store the scale as BF16/FP32.
The reference implementation now converts subnormal-correctly
(truncating); E5M2 block-256 grades rel-L2 0.0509 vs E4M3FN 0.0258 on
weight-like data, both round-tripping all finite codes exactly.

## Reference implementation

`fp8_dequant_ref.c` (this folder, compiles clean, self-test passes):
E4M3FN/E5M2 LUT decode, RNE encode with clamp-before-cast (the house
rule from the lane schism), block-256 quantize/dequantize with FP16
scale, and a self-test that round-trips random tensors and prints
rel-L2 against the house band (per-tensor e4m3fn ≈ 0.0265 on real
weights; block formats should land at or below it).

## Honest size

The integrated type is **not** a one-session build: enum + traits +
quants ≈ half a day; CPU backend path ≈ a day; convert/quantize tooling
≈ half a day; a Vulkan or HIP fast path is a separate multi-day piece
and #1708's speed question is only fully answered with one. Total
realistic scope: **2–4 days of focused work** for CPU-path integration,
plus the backend leg. That size is reported here as the result of the
C8 build step — the design, reference code, and patch skeleton are done;
the integration is queued work with its true size named, not a silent
park. Patch skeleton: `fp8-type.patch.txt` (unified-diff-shaped, NOT
applied to the house tree).
