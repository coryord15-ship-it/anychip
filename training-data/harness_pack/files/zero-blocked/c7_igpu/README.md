# Build C7 — iGPU compute vehicle via alternate lanes (frees 3 items)

**Zero-blocked build, Jan 1, 2027.** #1875, #1876, #1939 were blocked
because the iGPU's first FP16 GEMM hard-crashes the torch/HIP job lane
(two constructions, W12/W30 family). The block is the *lane*, not the
device. This build provides two alternate lanes to the same silicon:

1. **Vulkan lane** — `igpu_fp16_gemm.comp` (true float16 storage +
   arithmetic) + `igpu_host.c` (device enumeration by name, GEMM
   self-check, timing loop for the #1876 ceiling probe).
   Status: shader compiles (glslangValidator), host compiles clean.
   Execution record (Jan 1, 2027 PC smoke): on this VM's llvmpipe the
   pipeline creates fine but the float16 kernel crashes llvmpipe's JIT
   at dispatch. On the PC's RADV (device 0, 9070 XT) the first run
   FAULTED at dispatch — GPUVM protection fault, context lost, RADV
   hard recovery (box verified healthy immediately after; all devices
   enumerate). Root cause not established — leading candidate is the
   float16/16-bit-storage feature enablement in the host's device
   creation chain (the C1 host, which enables no features and uses
   uint buffers, passes on the same stack). NOT retried blindly: the
   lane is recorded as faulting-at-dispatch, and the fix (feature-chain
   correction + a guarded retest) is queued work, named here rather
   than silently parked. The raw-HIP lane below is untested.
2. **Raw-HIP lane** — `raw_hip_igpu.cu`: a minimal binary that sets
   exactly one device and calls hipBLAS directly, bypassing torch's
   multi-device init entirely. `build_hip.sh` takes the iGPU's arch from
   rocminfo at build time (never assumed). Prints the runtime's device
   name so the run proves which silicon it hit.

Either lane landing unblocks all three items; they are reclassified
QUEUED with this build as the run path.
