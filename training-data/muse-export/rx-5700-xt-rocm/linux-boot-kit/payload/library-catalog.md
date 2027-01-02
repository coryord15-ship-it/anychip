# gfx1010 library catalog — our own kernels/paths for the RX 5700 XT

Entries are recorded from completed, dual-reviewed queue jobs only.
Each entry: kernel/path, shapes, measured numbers, date, job id.

## Entry #1 — INT8 quantized linear (rocBLAS gemm_ex route)

- **Module:** `gfx1010_int8.py` — SHA-256 `2f9f579ccd2938e601006beffd8a97613c8a7c712b331509dc598818c5d06452`
- **Shipped to:** `D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\gfx1010_int8.py` (site-packages target per the job's in-venv resolution; copied + SHA-verified by job 20261209-111238, confirmed identical-in-place by job 20261209-112351)
- **Kernel/path:** rocBLAS `rocblas_gemm_ex` via ctypes: R_8I x R_8I -> R_32I, compute R_32I. Weights quantized per-channel INT8, activations per-token INT8, INT32 accumulate, dequantize to FP16 out. Device gate: HIP device named AMD Radeon RX 5700 XT + `gfx1010` confirmed in hipGetDeviceProperties bytes before any rocBLAS handle use. Does NOT use torch._int_mm or hipBLASLt (both broken on this stack — missing TensileLibrary_lazy_gfx1010.dat).
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010
- **Correctness:**
  - Raw INT8 GEMM vs int64 reference: exact, max_abs_diff 0 at (256,256,256) and (320,4096,4096)
  - Quantized linear vs CPU FP32 reference (M=64, K=1024, N=512): rel RMS err 0.01117 (stated tolerance 0.05), max abs err 0.0479, cosine 0.99994
  - GGUF shape replay (Qwen3.5-4B, synthetic weights, shapes only): 6 linear shapes, rel RMS 0.0118–0.0129
- **Speed (N=K=4096, gemm-only):** INT8 5.18 / 5.20 / 5.27 / 5.31 TOPS at M=320 / 576 / 1024 / 2048 (rerun range 5.18–5.30 TOPS) vs FP16 3.99 / 4.01 / 4.07 / 4.10 TF — INT8 wins at every LLM shape
- **End-to-end module forward** (host quantization + gemm + dequantize, single calls): 8.50 ms at M=320, 85.2 ms at M=2048 — host-side quantization is the bottleneck, recorded honestly
- **Date:** Dec 9, 2026
- **Jobs:** 20261209-111238-int8-weight-path (built + shipped; formal status failed on a post-success verdict-format crash) and 20261209-112351-int8-weight-path (clean rerun, exit 0, PASS verdict + this catalog entry emitted by the job itself)

## Entry #2 — BF16 shim (torch-level, BF16 via FP16/FP32)

- **Module:** `gfx1010_bf16.py` — SHA-256 `acd35443cb4e028db273e74a3f721a5e715a5c79bf18949eb97f78390f801dd7`
- **Shipped to:** `D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\gfx1010_bf16.py` (copied + SHA-verified by job 20261209-121730)
- **Kernel/path:** torch-level shim: `enable()`/`bf16_shim` patches `torch.matmul` and `F.linear` for BF16-on-gfx1010 calls only (device re-verified at enable; refcounted). In-range tensors upconvert BF16 -> FP16 (lossless), FP16 GEMM, result cast to BF16; ANY out-of-FP16-range element routes the whole call to FP32 compute — never clipped. Not intercepted (documented): `@`/`Tensor.matmul`, mm/bmm/addmm/einsum/SDPA, batched, backward.
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010
- **Correctness (tolerance stated up front: rel RMS <= 0.01, cosine >= 0.999, vs FP64 reference from the exact BF16 inputs):**
  - Shimmed matmul+linear at (320/576/1024, 4096, 4096) + odd shapes (33,257,129), (16,128,64): all pass, worst matmul rel RMS 0.00170; every correctness shape's route ASSERTED FP16 (ops delta 2 FP16 / 0 FP32 per shape — the route-coverage fix)
  - Range test (1e5 / -1e5 / subnormal spikes): FP32 route taken with exactly the expected 512 elements, rel RMS 0.00226, in tolerance
  - No-regression: FP16/FP32 matmul + FP16 linear bitwise identical shim-on vs shim-off
  - Baseline honesty: unshimmed BF16 matmul+linear SUCCEEDED on this stack in this job (rel RMS 0.00167) — recorded as succeeded-unshimmed; the Dec 8 rocblas status 2 was a direct rocBLAS BF16 gemm_ex probe, and torch's own BF16 path evidently routes differently. The shim's value is a guaranteed, range-safe route — not a rescue from a hard failure on the torch path.
- **Speed (torch F.linear, N=K=4096, route asserted FP16):** shimmed BF16 1.29 / 1.61 / 1.94 TF at M=320 / 576 / 1024 vs FP16 2.23 / 2.44 / 2.51 TF — overhead ratio 1.72x / 1.51x / 1.29x (host conversion cost, shrinking with M). Note: these are torch-level numbers, not comparable to the raw rocBLAS gemm_ex FP16 figures (4.16-4.32 TF, test 20).
- **Date:** Dec 9, 2026
- **Job:** 20261209-121730-bf16-shim (exit 0, PASS, catalog entry emitted by the job itself)

## Entry #3 — Fused attention kernel (hand-written HIP, gfx1010)

- **Module:** `gfx1010_attention.py` — SHA-256 `ae9388993d5e1b87390dae98700b437a990cbfb1b60fc29592b1fe2d0d66ada2`; DLL `gfx1010_attn.dll` — SHA-256 `2f2d90e1402687a7872329dfdbfce38493eee5908892e1a843c745da2f101394`
- **Shipped to:** `D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\gfx1010_attention.py` + `gfx1010_attn.dll` (copied + SHA-verified by job 20261209-123435)
- **Kernel/path:** hand-written HIP kernel compiled by hipcc `--offload-arch=gfx1010`, loaded via ctypes extern "C" launcher: one block per (row, query position), online softmax with FP32 running max/sum/accumulators, FP16 in/out (FP32-out variant), exact causal masking via qpos_offset. No shared memory, no wave intrinsics — v1 is correctness-first by design.
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010 (hipcc 7.16.26332 from the gfx1010 venv's own ROCm tree)
- **Correctness (bars stated up front: cosine >= 0.999 AND rel RMS <= 0.01 vs an FP64 reference, EVERY shape):** 9 FP16 shapes + 1 FP32-out re-run (batch 1-2, heads 4-8, sq/skv up to 512, head_dim 64/128, causal + non-causal, qpos_offset 255 decode case) — worst cosine 0.99999888, worst rel RMS 0.000213. PASS with ~47x margin on the RMS bar.
- **Speed (decode, sq=1, rows=8, median of 15):** fused 2.28 / 11.00 / 21.75 ms at skv 512 / 2048 / 4096 (d=64) and 4.42 / 21.61 / 43.21 ms (d=128) vs unfused torch 0.14-0.84 ms and SDPA 0.19-0.96 ms — the v1 kernel is 16-50x SLOWER than the unfused path (ratios 0.02-0.06). Recorded honestly: v1's per-thread redundant score recomputation is the cost; the parity claim earned is FUNCTIONAL (a working hand-written fused attention on RDNA1), not speed. Optimization is future kernel work.
- **Date:** Dec 9, 2026
- **Job:** 20261209-123435-fused-attention (exit 0, PASS, catalog entry emitted by the job itself; attempt 1, job 20261209-122745, died at the device gate on the arch-string bug — see Test Record test 26)

## Entry #4 — Fused INT4 GEMM kernel (hand-written HIP, in-kernel unpack)

- **Module:** `gfx1010_int4.py` — SHA-256 `68daece238f52f57605412e45789a1c0ff8253a71cac70fbe804208a7d79e457`; DLL `gfx1010_int4.dll` — SHA-256 `7628b1cc2d880d02c4894e43abebe127e2248622a812686b64462f21fdc55b5f`
- **Shipped to:** `D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\gfx1010_int4.py` + `gfx1010_int4.dll` (copied + SHA-verified by job 20261209-124442)
- **Kernel/path:** hand-written HIP kernel (hipcc `--offload-arch=gfx1010`, ctypes extern "C" launcher): INT4-packed operands stay packed in device memory (item 4e convention: values [-8,7], A packed along K, B packed along N, low nibble = even index, two's-complement nibbles), nibbles unpacked in-register during the GEMM, INT32 accumulate. V1: one thread per output element, no shared memory / tiling / wave intrinsics. Timed path uses `gemm_into` (caller-supplied pre-allocated output).
- **Device:** AMD Radeon RX 5700 XT, arch gfx1010 (hipcc 7.16.26332 from the gfx1010 venv's own ROCm tree)
- **Correctness:** EXACT — max_abs_diff 0 vs the int64 reference over the INT4 values at 256x256x256 and 320x4096x4096; pack roundtrip exact.
- **Speed (honest negative):** fused kernel 0.103 / 0.105 / 0.105 / 0.105 TOPS at M=320 / 576 / 1024 / 2048 (N=K=4096) — the simple v1 kernel's own cost exceeds the 48-80 ms host unpack it removes, so end-to-end vs item 4e's emulated route it is SLOWER at every shape (speedups 0.48x / 0.31x / 0.22x / 0.14x). No speed claim is made; the parity earned is FUNCTIONAL (a working fused INT4 GEMM with in-kernel unpack on RDNA1), and the emulated rocBLAS route (catalog #1's family) remains the fast INT4 path. Optimization (tiling/shared memory) is future kernel work.
- **Date:** Dec 9, 2026
- **Job:** 20261209-124442-int4-fused-gemm (exit 0, PASS, catalog entry emitted by the job itself)
