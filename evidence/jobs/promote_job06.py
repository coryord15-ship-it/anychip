#!/usr/bin/env python3
"""Promote job06 (5700 native session) cells into gfx1010.json."""
import json

P = "/home/hatch/workspace/amd-tools/profiles/gfx1010.json"
prof = json.load(open(P))
c = prof["cells"]
J = "job 20261212-183623-discovery-5700-natives"

# fp16: grid canonical supersedes; Dec 10 record stays in evidence
c["fp16"]["measured"] = 2.866
c["fp16"]["error"] = 0.000271
c["fp16"]["evidence"] += (
    f" GRID SESSION ({J}): hipblasLt-1010 heuristic returns NO algorithms for the grid TT 2048^3 shape "
    "(heur_status=0 cnt=0 - the Stage-12 install's generated library does not cover this configuration through "
    "the standard heuristic); the rocBLAS-1010 hipblas GemmEx route measured 2.866 TF, rel-RMS err 2.71e-04 vs the "
    "CPU FP64 anchor - that is the grid's canonical value (TT convention; the Dec 10 plateau was a different "
    "orientation/shape family, same orientation sensitivity the 9070 shows).")

# bf16: stays shimmed (no BF16 hardware on RDNA1; library conversion route), grid number supersedes
c["bf16"]["measured"] = 2.696
c["bf16"]["error"] = 0.00204
c["bf16"]["evidence"] += (
    f" GRID SESSION ({J}): hipblasLt-1010 heuristic cnt=0 for bf16; rocBLAS-1010 hipblas GemmEx bf16 measured "
    "2.696 TF, rel-RMS err 2.04e-03 vs the FP64 anchor - the library's conversion route is the fastest measured "
    "shim on this card and is the grid's canonical value.")

# fp32: grid canonical supersedes
c["fp32"]["measured"] = 5.344
c["fp32"]["error"] = 7.86e-07
c["fp32"]["evidence"] += (
    f" GRID SESSION ({J}): hipblasLt-1010 heuristic cnt=0 for the grid shape; rocBLAS-1010 hipblas GemmEx fp32 "
    "measured 5.344 TF, rel-RMS err 7.86e-07 vs the FP64 anchor - the grid's canonical library-path value "
    "(the hand SGEMM's 6.0 TF at 9216 remains the hand-kernel record, not the library path).")

# fp64: SUPERSEDED - rocBLAS dgemm measured directly, works
c["fp64"] = {
    "status": "native",
    "measured": 0.595,
    "error": 0.0,
    "evidence": (
        f"GRID SESSION ({J}): rocBLAS-1010 hipblasDgemm measured DIRECTLY at 2048^3: 0.595 TF, error EXACTLY 0.0 "
        "vs the CPU FP64 anchor. This supersedes the prior absent cell, whose basis was the staged hipBLASLt DD "
        "route only: all 4 heuristic-returned hipblasLt DD algorithms fault on the first matmul with 'an illegal "
        "memory access was encountered' at hipDeviceSynchronize (Stage 3 report, stage3-probe-and-tuning.md). "
        "The rocBLAS path was the expected route in that same report; it is now measured, and it works.")}

# int8: grid canonical supersedes
c["int8"]["measured"] = 4.532
c["int8"]["error"] = 0.07
c["int8"]["evidence"] += (
    f" GRID SESSION ({J}): hipblasLt-1010 heuristic cnt=0 for int8; rocBLAS-1010 hipblas GemmEx int8 (int32 "
    "accumulate, per-tensor scales, real weights) measured 4.532 TF, rel-RMS err 7.00e-02 vs the FP64 anchor - "
    "the grid's canonical value; the Dec 9 library-file-1 figure (5.18-5.30 TOPS, exactness-gated weight GEMM) "
    "stands as its own record on its own shapes.")

# complex natives (new cells)
c["complex_fp32"] = {
    "status": "native", "measured": 4.013, "error": 1.11e-06,
    "evidence": (f"GRID SESSION ({J}): rocBLAS-1010 cgemm at 2048^3, 4.013 TF, rel-RMS err 1.11e-06 vs the "
                 "FP64 complex anchor (operands composed from the two real operand matrices).")}
c["complex_fp64"] = {
    "status": "native", "measured": 0.621, "error": 0.0,
    "evidence": (f"GRID SESSION ({J}): rocBLAS-1010 zgemm at 2048^3, 0.621 TF, error EXACTLY 0.0 vs the FP64 "
                 "complex anchor.")}

prof["source"] += (f" Job06 grid-session cells promoted Dec 12, ~6:40 PM EST ({J}): fp16/bf16/fp32/int8 grid "
                   "canonicals, fp64 superseded absent->native by direct rocBLAS dgemm measurement, complex natives added.")
json.dump(prof, open(P, "w"), indent=2)
print(f"cells now: {len(c)}")
