#!/usr/bin/env python3
"""Create profiles/cpu+igpu9900.json from job13 and record its candidate
runs into profiles/candidates.json.

SUPERSEDED Dec 17, 2026: the "CPU row (0.054 TF)" comparison below is
stale — the Dec 12 CPU row was single-core because the system BLAS is
BLIS-OpenMP and threads on OMP_NUM_THREADS, not OPENBLAS_NUM_THREADS;
the refreshed fp32 row is 1.949 TF at 8 of 12 cores. The combo
measurements themselves stand (properly threaded venv stack, bound by
the joint wall with the iGPU) and were not re-measured. See
../CORRECTION-CPU-ROW.md. Kept as evidence of what ran; the guard below
refuses to overwrite the corrected combo profile or the candidates file.
"""
import json, os, sys

for _P in ("/home/hatch/workspace/amd-tools/profiles/cpu+igpu9900.json",
           "/home/hatch/workspace/amd-tools/profiles/candidates.json"):
    if os.path.exists(_P) and "correction_20261217" in open(_P).read():
        sys.exit("refusing: %s holds the Dec 17 CPU-row correction; "
                 "this Dec 12 promotion script would clobber it. "
                 "See ../CORRECTION-CPU-ROW.md" % os.path.basename(_P))

J13 = "job 20261212-195345-discovery-combo-session"
BASE = ("Grid protocol (2048^3, real Qwen4 operands, CPU FP64 anchor), combo measured as its own device (" + J13 + "): "
        "per round one GEMM of the type's semantics runs on the CPU (numpy, venv-torch62 stack) and one concurrently "
        "on the iGPU (torch 2.5.1+rocm6.2, HIP_VISIBLE_DEVICES=2 + HSA_OVERRIDE_GFX_VERSION=10.3.0); cell reports "
        "aggregate TF = 2 problems / joint wall and the worse side's error. The venv-stack numpy CPU sgemm runs "
        "~0.55 TF (properly threaded), unlike the system-python stack measured in the CPU row (0.054 TF) - the "
        "pair's CPU side is the same silicon on a different library stack, stated here for honesty. ")
cells = {}
def add(name, tf, err, route, note):
    cells[name] = {"status": "emulated", "measured": tf, "error": err,
                   "evidence": BASE + "Route: " + route + ". " + note}

add("fp32", 0.7850429976590161, 7.853589786547005e-07, "emulated combo split-batch (fp32 carriers both sides)", "The pair's fp32: aggregate 0.785 TF.")
add("fp64", 0.06345115628976972, 0.0, "emulated combo split-batch (fp64 carriers both sides)", "The pair's fp64: aggregate 0.0635 TF, error exactly 0.0 on both sides.")
add("fp16", 1.1129873578878284, 0.00034096387848226367, "emulated combo split-batch (fp16-grid operands; CPU fp32 carrier + iGPU fp16 carrier)", "fp16-grid operands executed by the pair; aggregate 1.11 TF.")
add("bf16", 1.0753676788937476, 0.0020544687563568854, "emulated combo split-batch (CPU fp32 carrier + iGPU fp16 carrier)", "bf16-grid operands executed by the pair; worst side is the iGPU's fp16-carrier emulation (2.05e-03).")
add("complex_fp32", 0.7947296846983465, 7.855015335866554e-07, "emulated combo split-batch (CPU numpy complex + iGPU real decomposition)", "Complex pair: CPU side runs numpy complex matmul; iGPU side decomposes (torch complex is broken on gfx1036 - job10l).")
add("complex_fp64", 0.06608476164640628, 0.0, "emulated combo split-batch (CPU numpy complex + iGPU real decomposition)", "Complex pair at fp64; error exactly 0.0.")
add("complex_fp16", 0.805467727454494, 0.00025971259628293324, "emulated combo split-batch (CPU numpy complex + iGPU real decomposition)", "fp16 components; complex product decomposed on the iGPU side.")

EMU = [
 ("fp4_e2m1", 1.1569578622508454, 1.0, "CPU fp32 carrier + iGPU fp16 carrier", "Plain unscaled e2m1 degenerates on real weights (operand rel-RMS 1.000) - same verdict on every device."),
 ("fp6_e3m2", 1.0700625472697254, 0.9979275664049384, "CPU fp32 carrier + iGPU fp16 carrier", "Plain unscaled e3m2 degenerates on real weights (operand rel-RMS 0.977)."),
 ("fp6_e2m3", 1.3462997447707987, 1.0001478957843084, "CPU fp32 carrier + iGPU fp16 carrier", "Plain unscaled e3m3 degenerates on real weights (operand rel-RMS 1.000)."),
 ("fp8_e4m3_fnuz", 0.9553851841245349, 0.04059346518932673, "CPU fp32 carrier + iGPU fp16 carrier", "Kit registry layout (fnuz), vectorized quantizer."),
 ("fp8_e5m2_fnuz", 1.0090151720173246, 0.06884629249970588, "CPU fp32 carrier + iGPU fp16 carrier", "Kit registry layout (fnuz), vectorized quantizer."),
 ("fp16_arm_alt", 0.8187134336760229, 0.000270598361175202, "fp32 carriers both sides", "ARM alternate FP16 layout per kit registry."),
 ("fp8_e4m3", 1.2606953854249654, 0.034624613444893544, "CPU fp32 carrier + iGPU fp16 carrier", "Per-tensor scaled FP8 grid (the type's real usage)."),
 ("fp8_e5m2", 1.3384156524082846, 0.0690337053959374, "CPU fp32 carrier + iGPU fp16 carrier", "Per-tensor scaled FP8 grid."),
 ("tf32", 0.776971562669846, 0.000270598361175202, "fp32 carriers both sides", "Mantissa-rounded operands (the stack reports HIPBLAS_TF32_TENSOR_OP_MATH unavailable)."),
 ("fp80_x87", 0.06509901531058042, 0.0, "fp64 carriers both sides", "Operands rounded through x87 80-bit longdouble."),
 ("fp128", 0.0651210127798606, 0.0, "fp64 carriers both sides", "fp128-grid quantization is the identity on float64 data."),
 ("decimal32", 0.06508349191750819, 1.7291265288391725e-07, "fp64 carriers both sides", "Decimal module, 7 significant digits."),
 ("decimal64", 0.06524772192272309, 1.7672100967232937e-16, "fp64 carriers both sides", "Decimal module, 16 significant digits; worst side is the iGPU fp64 GEMM's accumulation order (1.77e-16 vs the CPU side's 1.48e-16)."),
 ("decimal128", 0.06524554118466695, 0.0, "fp64 carriers both sides", "Decimal module, 34 significant digits."),
 ("int4", 1.1219482959909055, 0.92522915671593, "CPU fp32 carrier + iGPU fp16 carrier", "Kit per-tensor symmetric int quantization."),
 ("int8", 1.154417652431618, 0.07003199624730688, "CPU fp32 carrier + iGPU fp16 carrier", "Kit per-tensor symmetric int quantization."),
 ("uint8", 1.226797195015659, 6.403921121798643, "CPU fp32 carrier + iGPU fp16 carrier", "Kit per-tensor SYMMETRIC quantization of signed data into an unsigned grid saturates half the range (operand rel-RMS 0.711) - same trap on every device."),
 ("int16", 0.777144520555566, 0.00026984597003603034, "fp32 carriers both sides", "Kit per-tensor symmetric int quantization."),
 ("uint16", 1.206799205392226, 6.408542954732598, "CPU fp32 carrier + iGPU fp16 carrier", "Same unsigned-symmetric saturation as uint8 (operand rel-RMS 0.711)."),
 ("int32", 0.06501025832827334, 4.115688720660827e-09, "fp64 carriers both sides", "Kit per-tensor symmetric int quantization."),
 ("uint32", 1.0417702214889197, 6.408536529986829, "CPU fp32 carrier + iGPU fp16 carrier", "Same unsigned-symmetric saturation as uint8."),
 ("int64", 0.06501823515791483, 1.994529038041427e-17, "fp64 carriers both sides", "Kit per-tensor symmetric int quantization."),
 ("uint64", 1.3032574807708064, 6.408536530046696, "CPU fp32 carrier + iGPU fp16 carrier", "Same unsigned-symmetric saturation as uint8."),
 ("mxfp4", 1.143750239990203, 0.1579022508260469, "CPU fp32 carrier + iGPU fp16 carrier", "Kit MXFP4 spec (e2m1 elements, block 32, E8M0 scales)."),
 ("mxint8", 1.1366852736502553, 0.011225505157687712, "CPU fp32 carrier + iGPU fp16 carrier", "Kit MXINT8 spec (int8 elements, block 32, E8M0 scales)."),
 ("mxfp8", 1.1241585062226305, 0.03471427943340767, "CPU fp32 carrier + iGPU fp16 carrier", "e4m3 element variant, block 32, E8M0 scales."),
 ("mxfp6", 1.2578116286863594, 0.06886000215156912, "CPU fp32 carrier + iGPU fp16 carrier", "e3m2 element variant, block 32, E8M0 scales."),
 ("nvfp4", 1.2316638371111275, 0.17930263081881756, "CPU fp32 carrier + iGPU fp16 carrier", "Kit block spec with FP8 E4M3 block scales (block 16); NVFP4's per-tensor FP32 scale is not expressible in the kit - error is an upper bound."),
]
for name, tf, err, route, note in EMU:
    add(name, tf, err, route, note)

ISA = [
 ("cpu_int8_vnni_vector", 1.1211761598577508, 0.07003199624730688, "VNNI semantics: groups of 4 int8 multiply-accumulate into one int32 - int8-grid operands on the pair's carriers (CPU fp32 + iGPU fp16)."),
 ("amx_tile_int8", 1.1613512600561353, 0.07003199624730688, "AMX tile semantics: int8 tile outer products accumulate into int32 tiles - int8-grid operands on the pair's carriers."),
 ("neon_int8_vector", 1.146230210571942, 0.07003199624730688, "NEON SDOT semantics: groups of 4 int8 dot into int32 lanes - int8-grid operands on the pair's carriers."),
 ("arm_int8_dot_vector", 1.2741716055299737, 0.07003199624730688, "ARM int8 dot-product semantics - int8-grid operands on the pair's carriers."),
 ("mve_int8_vector", 1.1233872923085346, 0.07003199624730688, "MVE integer-vector semantics - int8-grid operands on the pair's carriers."),
 ("neon_fp32_vector", 0.7923375297091678, 7.853589786547005e-07, "NEON fp32 vector semantics, executed on the pair's fp32 carriers."),
 ("sve_fp32_vector", 0.8086740976985348, 7.853589786547005e-07, "SVE fp32 vector semantics (predicated vector FMA), executed on the pair's fp32 carriers."),
 ("sme_za_tile_fp32", 0.8342429920903645, 7.853589786547005e-07, "SME ZA tile semantics: fp32 outer-product accumulation, executed on the pair's fp32 carriers."),
 ("mve_fp32_vector", 0.7987618623684419, 7.853589786547005e-07, "MVE fp32 vector semantics, executed on the pair's fp32 carriers."),
 ("avx512_fp16_vector", 0.7871503637954381, 0.000270598361175202, "AVX512-FP16 semantics: fp16 elements with fp32 accumulation; fp16-grid operands on the pair's fp32 carriers."),
 ("neon_fp16_vector", 0.8418908671325124, 0.000270598361175202, "NEON fp16 vector semantics: fp16 elements, fp32 accumulation; fp16-grid operands on the pair's fp32 carriers."),
 ("mve_fp16_vector", 0.8438673479743348, 0.000270598361175202, "MVE fp16 vector semantics: fp16 elements, fp32 accumulation; fp16-grid operands on the pair's fp32 carriers."),
 ("cpu_bf16_dot_vector", 1.1532006264576942, 0.0020544687563568854, "AVX512-BF16 dot semantics: pairs of bf16 multiply-accumulate into fp32; bf16-grid operands on the pair's carriers (CPU fp32 + iGPU fp16)."),
 ("amx_tile_bf16", 1.1030108372690226, 0.0020544687563568854, "AMX tile semantics: bf16 tile outer products accumulate into fp32 tiles; bf16-grid operands on the pair's carriers."),
 ("arm_bf16_dot_vector", 1.102683757571211, 0.0020544687563568854, "ARM bf16 dot-product semantics: bf16 elements accumulate into fp32; bf16-grid operands on the pair's carriers."),
 ("neon_fp64_vector", 0.06431352608054158, 0.0, "NEON fp64 vector semantics, executed on the pair's fp64 carriers."),
 ("sve_fp64_vector", 0.06490880147213794, 0.0, "SVE fp64 vector semantics, executed on the pair's fp64 carriers."),
]
for name, tf, err, note in ISA:
    cells[name] = {"status": "emulated", "measured": tf, "error": err,
                   "evidence": "ISA-composite type measured as an EMULATION of its semantics (charter correction, Dec 12, 6:58 PM) - " + BASE + note}

prof = {"device": "cpu+igpu9900", "kind": "combo",
        "source": ("Combo profile created Dec 12, ~8:00 PM EST from " + J13 + " (60 cells: 52 registry + 8 candidate runs). "
                   "The pair measured as its own device per the charter; concurrency exists only WITHIN the pair, "
                   "which is the combo's definition - all other sessions were serial."),
        "cells": cells}
json.dump(prof, open("/home/hatch/workspace/amd-tools/profiles/cpu+igpu9900.json", "w"), indent=2)
print("combo cells:", len(cells))

CP = "/home/hatch/workspace/amd-tools/profiles/candidates.json"
cand = json.load(open(CP))
cand["cpu+igpu9900"] = [
 {"name": "B8-X2", "spec": "blk_int8el_b32_fp16", "tf": 1.3156429709620379, "err": 0.007459458207252387, "route": "emulated combo split-batch (CPU fp32 carrier + iGPU fp16 carrier) (job13)"},
 {"name": "blk_int8el_b16_fp16", "spec": "blk_int8el_b16_fp16", "tf": 1.1426839839831437, "err": 0.006386407633175293, "route": "emulated combo split-batch (CPU fp32 carrier + iGPU fp16 carrier) (job13)"},
 {"name": "B8-X1", "spec": "blk_f8_e3m4_b32_fp16", "tf": 1.181254393616937, "err": 0.015015872796796085, "route": "emulated combo split-batch (CPU fp32 carrier + iGPU fp16 carrier) (job13) - house type"},
 {"name": "blk_f8_e4m3_b32_fp16", "spec": "blk_f8_e4m3_b32_fp16", "tf": 1.1722339862659543, "err": 0.030342259862685916, "route": "emulated combo split-batch (CPU fp32 carrier + iGPU fp16 carrier) (job13)"},
 {"name": "blk_int4el_b16_fp16", "spec": "blk_int4el_b16_fp16", "tf": 1.1267011804562983, "err": 0.11599234652406076, "route": "emulated combo split-batch (CPU fp32 carrier + iGPU fp16 carrier) (job13)"},
 {"name": "B4-X1", "spec": "blk_int4el_b32_fp16", "tf": 1.1318295818135649, "err": 0.13539490462067705, "route": "emulated combo split-batch (CPU fp32 carrier + iGPU fp16 carrier) (job13)"},
 {"name": "F4-X1", "spec": "f4_e1m2", "tf": 1.188287462274108, "err": 1.0, "route": "emulated combo split-batch (CPU fp32 carrier + iGPU fp16 carrier) (job13) - house type, degenerate on real weights"},
 {"name": "f16_e4m11", "spec": "f16_e4m11", "tf": 0.7797064724073695, "err": 0.00024130004099429215, "route": "emulated combo split-batch (fp32 carriers both sides) (job13)"},
]
json.dump(cand, open(CP, "w"), indent=2)
print("candidates cpu+igpu9900:", len(cand["cpu+igpu9900"]))
