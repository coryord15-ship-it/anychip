# Executor interface

Every measurement lane plugs into soak and the suggestion loop through
this interface. A lane that cannot run a planned cell still returns a
result. Nothing is skipped without a status.

## Common methods

Each executor implements:

1. `plan` — return the cells this lane owns for the current grid.
2. `run` — execute one cell and return timing, metric, and unit.
3. `verify` — check the result against the lane's reference. NaN and Inf
   checks run on the native lane only.
4. `label` — record format, shape, layout, input set, backend, dtypes,
   BLAS backend, and workspace.
5. `stamps` — record power, clocks, and thermals from the measured device.
6. `wall` — return a wall with the reason when the cell cannot finish.

## Run path per device

Each executor declares one run path for each device:

- `native` — the device runs the format directly.
- `built` — a user-provided library prefix supplies the path, for example
  the owner's gfx1010 stage-12 BLAS.
- `emulated` — a verified codec path.
- `not-applicable` — with the reason.

## Owner standards

Every lane runs across all processors. On the owner rig that is the
RX 9070 XT (`gfx1201`), the RX 5700 XT (`gfx1010`), the Ryzen iGPU
(`gfx1036`), and the Ryzen 9 9900X3D CPU. Later vendors use the same
rule: NVIDIA, Intel, and other CPUs. Soak iterates devices as well as
cells. No device is omitted from the plan.

The matrix is the full grid: every processor, every data format, every
input data set, and every library or backend that can run the test.

Backends: torch, hipBLASLt (direct), rocBLAS (direct), Triton,
Vulkan/RADV compute, ggml/llama.cpp, torch CPU, numpy/OpenBLAS,
oneDNN/MKL where present, AOCL/BLIS for AMD CPUs, and cuBLAS/cuBLASLt
or oneAPI/oneMKL when those vendors appear.

Input data sets: uniform random, normal, zeros, ones, skewed or
heavy-tail, outlier-injected, denormal-heavy, NaN/Inf-seeded on the
native lane only, and real tensors from local model weights referenced
by path and sha256. Weights are not committed.

Every combination is planned. Each one ends as measured, emulated,
needs-emulation, needs-executor, not-applicable with a reason, or wall
with a reason. The summary shows coverage of the full grid as a
percentage, with a breakdown by axis. Soak walks the whole grid and
runs uncovered combinations first.

## Lanes

| Lane | Executor duty |
| --- | --- |
| Census | Reproduce the pinned hand cells and fail outside the stated tolerance. |
| Soak | Walk the full grid, checkpoint, and resume. |
| Emulation | Quantize, run GEMM, re-encode, and verify against float64. |
| Questions | Map each catalog tag to a generic experiment. |
| BLAS pick | Enumerate hipBLASLt or rocBLAS solutions, record the pick and the top candidates. |
| HIP intrinsic | Compile with hipcc, run, verify, and stamp sclk from the measured device. |
| FP8 hammer | Run the hammer families with a correctness check. |
| Why-phase | Hunt the recorded why-phase gaps. |
| Accuracy | Score local real-tensor fixtures by path and sha256. |
| Memory and system | Infinity Cache, copy bandwidth, power, clocks, pinning, and cross-card interference. |
| Upstream repro | Rebuild a filed upstream case and record the outcome. |
| Multi-device | Run the same cell set on each processor and write a side-by-side comparison. |
| Other backends | Vulkan/RADV, Triton, and ggml/llama.cpp. |
| Library and model | Build missing libraries and run model-level plugins. |
