#!/usr/bin/env python3
"""Promote job07 (5700 emulated session) cells into gfx1010.json + ISA rows.
int4: the Dec 9 INT8-path cell stays canonical; job07's fp16-carrier run is
appended to its evidence as the alternate route."""
import json

P = "/home/hatch/workspace/amd-tools/profiles/gfx1010.json"
prof = json.load(open(P))
cells = prof["cells"]
JOB = "job 20261212-183852-discovery-5700-emulated"
BASE = ("Grid protocol (2048^3, real Qwen4 operands, CPU FP64 anchor): operands quantized to the type's grid "
        "with kit semantics, dequantized to the carrier (rocBLAS-1010 hipblas GemmEx fp16/fp32 or rocBLAS dgemm), "
        "GEMM on gfx1010 - " + JOB + ". ")

EMU = [
 ("fp4_e2m1", 2.874, 1.0, "fp16 carrier. Plain unscaled e2m1 degenerates on real weights (operand rel-RMS 1.000, err 1.0) - same verdict as gfx1201 and the sweep."),
 ("fp6_e3m2", 2.859, 0.9979275664049391, "fp16 carrier. Plain unscaled e3m2 degenerates on real weights (operand rel-RMS 0.977)."),
 ("fp6_e2m3", 2.839, 1.0001478957843088, "fp16 carrier. Plain unscaled e2m3 degenerates on real weights (operand rel-RMS 1.000)."),
 ("fp8_e4m3_fnuz", 2.844, 0.04059285296136803, "fp16 carrier; kit registry layout (fnuz), vectorized quantizer."),
 ("fp8_e5m2_fnuz", 2.816, 0.06884590327745292, "fp16 carrier; kit registry layout (fnuz), vectorized quantizer."),
 ("fp16_arm_alt", 5.566, 0.00027059917323580624, "fp32 carrier (rocBLAS-1010 GemmEx fp32 at 5.57 TF); ARM alternate FP16 layout per kit registry."),
 ("tf32", 5.563, 0.00027059917323580624, "fp32 carrier. No native TF32 path in this stack (job06: rocBLAS TF32 math mode not in the 7.2.4 headers); mantissa-rounded operands + FP32 carrier GEMM."),
 ("fp80_x87", 0.597, 0.0, "fp64 carrier (rocBLAS-1010 dgemm); operands rounded through x87 80-bit longdouble."),
 ("fp128", 0.596, 0.0, "fp64 carrier; fp128-grid quantization is the identity on float64 data - measures the FP64-carrier execution, honestly labeled."),
 ("decimal32", 0.595, 1.7291265288252984e-07, "fp64 carrier; decimal module, 7 significant digits."),
 ("decimal64", 0.596, 1.48118799996512e-16, "fp64 carrier; decimal module, 16 significant digits."),
 ("decimal128", 0.596, 0.0, "fp64 carrier; decimal module, 34 significant digits."),
 ("uint8", 2.848, 6.4039214376358435, "fp16 carrier; kit per-tensor SYMMETRIC quantization of signed data into an unsigned grid saturates half the range (operand rel-RMS 0.711, err 6.40) - kit semantics measured as defined, same trap as gfx1201."),
 ("int16", 5.465, 0.0002698459898318273, "fp32 carrier; kit per-tensor symmetric int quantization."),
 ("uint16", 2.811, 6.408543657129202, "fp16 carrier; same unsigned-symmetric saturation as uint8 (operand rel-RMS 0.711)."),
 ("int32", 0.595, 4.115688719642155e-09, "fp64 carrier; kit per-tensor symmetric int quantization."),
 ("uint32", 2.837, 6.408514664386594, "fp16 carrier; same unsigned-symmetric saturation as uint8 (operand rel-RMS 0.711)."),
 ("int64", 0.595, 1.9027049055707457e-17, "fp64 carrier; kit per-tensor symmetric int quantization."),
 ("uint64", 2.813, 6.408515576285489, "fp16 carrier; same unsigned-symmetric saturation as uint8 (operand rel-RMS 0.711)."),
 ("mxfp4", 2.863, 0.15790209779567813, "fp16 carrier; kit MXFP4 spec (e2m1 elements, block 32, E8M0 scales)."),
 ("mxint8", 2.862, 0.01122358946320042, "fp16 carrier; kit MXINT8 spec (int8 elements, block 32, E8M0 scales)."),
 ("mxfp8", 2.875, 0.03471372898459045, "fp16 carrier; e4m3 element variant, block 32, E8M0 scales."),
 ("mxfp6", 2.864, 0.06885964941106702, "fp16 carrier; e3m2 element variant, block 32, E8M0 scales."),
 ("nvfp4", 2.858, 0.1793022874784475, "fp16 carrier; kit block spec with FP8 E4M3 block scales (block 16); NVFP4's per-tensor FP32 scale is not expressible in the kit - error is an upper bound."),
 ("complex_fp16", 4.039, 0.0002597133878585021, "Components rounded to fp16, complex GEMM via rocBLAS-1010 cgemm (fp32 carrier) - " + JOB + "."),
]
for name, tf, err, note in EMU:
    assert name not in cells, name
    cells[name] = {"status": "emulated", "measured": tf, "error": err, "evidence": BASE + note}

# int4 alternate route appended to the existing (canonical INT8-path) cell
cells["int4"]["evidence"] += (
    f" GRID SESSION ({JOB}): the fp16-carrier emulated route was also measured at 2048^3: 2.875 TF, rel-RMS err "
    "0.925 (per-tensor int4 is coarse; the INT8-path route above remains canonical - it is both faster and exact).")

ISA = ["avx512_fp16_vector", "cpu_bf16_dot_vector", "cpu_int8_vnni_vector",
       "amx_tile_int8", "amx_tile_bf16",
       "neon_int8_vector", "neon_fp16_vector", "neon_fp32_vector", "neon_fp64_vector",
       "arm_int8_dot_vector", "arm_bf16_dot_vector",
       "sve_fp32_vector", "sve_fp64_vector", "sme_za_tile_fp32",
       "mve_int8_vector", "mve_fp16_vector", "mve_fp32_vector"]
for name in ISA:
    assert name not in cells, name
    cells[name] = {"status": "absent",
                   "evidence": ("CPU-ISA composite type (x86/ARM vector or tile ISA feature), not a GPU data type: "
                                "gfx1010 exposes no such instruction path and no GPU library route exists for it - "
                                "labeled absent-with-reason per the stage's scope-expansion protocol (Dec 12, 5:43 PM). "
                                "Measured where it lives: the 9900X3D CPU row (x86 rows); ARM rows absent on every device in this rig.")}

prof["source"] += (f" Job07 emulated cells + ISA rows promoted Dec 12, ~6:45 PM EST ({JOB}). "
                   "fp8_e4m3/fp8_e5m2 cells follow from job08 (native attempt refused in job06, heuristic cnt=0).")
json.dump(prof, open(P, "w"), indent=2)
print(f"cells now: {len(cells)}")
