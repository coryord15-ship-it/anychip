#!/usr/bin/env python3
"""Create profiles/cpu.json and promote job09d (CPU session part 1).

SUPERSEDED Dec 17, 2026: the Dec 12 numbers and the OpenBLAS explanation
below were wrong (system BLAS is BLIS-OpenMP, which threads on
OMP_NUM_THREADS). See ../CORRECTION-CPU-ROW.md. Kept as evidence of what
ran; the guard below refuses to overwrite the corrected cpu.json.
"""
import json, os, sys

P = "/home/hatch/workspace/amd-tools/profiles/cpu.json"
if os.path.exists(P):
    _existing = open(P).read()
    if "correction_20261217" in _existing or "history_dec12" in _existing:
        sys.exit("refusing: cpu.json holds the Dec 17 corrected CPU row; "
                 "this Dec 12 promotion script would clobber it. "
                 "See ../CORRECTION-CPU-ROW.md")
JOB = "job 20261212-190808-discovery-cpu-part1c"
BASE = ("Grid protocol (2048^3, real Qwen4 operands, CPU FP64 anchor): measured on the 9900X3D in the box's "
        "installed Python stack (numpy 1.26.4/OpenBLAS - recon job 20261212-184548-discovery-cpu-recon: "
        "OpenBLAS runs effectively single-threaded here, 0.054 TF sgemm regardless of OPENBLAS_NUM_THREADS; "
        "system BLIS is installed but all three ctypes call conventions segfault, rc=-11, diag job "
        "20261212-190706-discovery-blis-diag - the numpy route is this stack's honest route) - " + JOB + ". ")

prof = {"device": "9900X3D", "kind": "cpu",
        "source": "Created Dec 12, ~7:12 PM EST for the capability campaign; CPU session jobs 09d/09e/09f.",
        "cells": {}}
cells = prof["cells"]

NATIVE = [
 ("fp64", 0.02713847775628981, 0.0, "native numpy/OpenBLAS dgemm - the anchor route itself (Cref was computed with this route; the cell verifies the anchor reproduces itself exactly)."),
 ("fp32", 0.05436096133029545, 2.7493594464351306e-07, "native numpy/OpenBLAS sgemm."),
 ("complex_fp64", 0.020025766047338498, 0.0, "native numpy/OpenBLAS zgemm; complex flops counted 4x real (8MNK), same convention as the GPU cells."),
 ("complex_fp32", 0.04043170121216978, 3.008797579939466e-07, "native numpy/OpenBLAS cgemm; complex flops counted 4x real."),
]
for name, tf, err, note in NATIVE:
    cells[name] = {"status": "native", "measured": tf, "error": err, "evidence": BASE + note}

cells["fp16"] = {"status": "shimmed", "measured": 0.0008185183524682837, "error": 0.00034096821847442457,
    "evidence": BASE + ("numpy float16 matmul: operands stored fp16, compute upconverted to fp32, result rounded "
                        "back to fp16 (diag job 20261212-185334-discovery-cpu-diag: 20.7 s per 2048^3 matmul, "
                        "0.0008 TF) - a conversion shim, honestly labeled; avx512_fp16 was NOT among the cpuinfo "
                        "flags in the recon and no FP16 library route is installed (torch absent).")}

EMU = [
 ("fp4_e2m1", 0.05486645156023283, 1.0, "fp32 carrier. Plain unscaled e2m1 degenerates on real weights (operand rel-RMS 1.000) - same verdict on every device."),
 ("fp6_e3m2", 0.054687038016422065, 0.9979275664049391, "fp32 carrier. Plain unscaled e3m2 degenerates on real weights (operand rel-RMS 0.977)."),
 ("fp6_e2m3", 0.05464337401499908, 1.0001478957843088, "fp32 carrier. Plain unscaled e3m3 degenerates on real weights (operand rel-RMS 1.000)."),
 ("fp8_e4m3_fnuz", 0.05433307963020701, 0.04059285296136803, "fp32 carrier; kit registry layout (fnuz), vectorized quantizer."),
 ("fp8_e5m2_fnuz", 0.054161874581832206, 0.06884590327187338, "fp32 carrier; kit registry layout (fnuz), vectorized quantizer."),
 ("fp16_arm_alt", 0.05404748537243128, 0.00027059792681495364, "fp32 carrier; ARM alternate FP16 layout per kit registry."),
 ("fp8_e4m3", 0.053921866247391655, 0.03462461575453481, "fp32 carrier; per-tensor scaled FP8 grid (the type's real usage) - error matches the GPUs' FP8 cells (3.46e-02)."),
 ("fp8_e5m2", 0.05403366127976132, 0.06903370883577062, "fp32 carrier; per-tensor scaled FP8 grid - error matches the GPUs' FP8 cells (6.90e-02)."),
 ("bf16", 0.054187218312111464, 0.002044024483844499, "fp32 carrier; operands rounded to the bf16 grid (RNE). avx512_bf16 IS present in silicon (recon flags) but no library route is installed (torch absent), so the CPU bf16 cell is an emulation here; the ISA row itself is measured separately in job09f."),
 ("tf32", 0.05405126193189467, 0.00027059792681495364, "fp32 carrier; mantissa-rounded operands."),
 ("fp80_x87", 0.027033988721548722, 0.0, "fp64 carrier; operands rounded through x87 80-bit longdouble (native to this CPU's FPU)."),
 ("fp128", 0.0270002649081895, 0.0, "fp64 carrier; fp128-grid quantization is the identity on float64 data."),
 ("decimal32", 0.02689127654013829, 1.729126528836318e-07, "fp64 carrier; decimal module, 7 significant digits."),
 ("decimal64", 0.02702969995448139, 1.6876494812136192e-16, "fp64 carrier; decimal module, 16 significant digits."),
 ("decimal128", 0.027070678720663308, 0.0, "fp64 carrier; decimal module, 34 significant digits."),
 ("complex_fp16", 0.04039217757408132, 0.00025971189997877573, "Components rounded to fp16, complex GEMM via numpy cgemm (fp32 carrier)."),
]
for name, tf, err, note in EMU:
    cells[name] = {"status": "emulated", "measured": tf, "error": err, "evidence": BASE + note}

json.dump(prof, open(P, "w"), indent=2)
print(f"cpu.json created: {len(cells)} cells")
