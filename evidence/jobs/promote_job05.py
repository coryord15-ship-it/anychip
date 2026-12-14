#!/usr/bin/env python3
"""Promote job05 (9070 emulated session) cells into gfx1201.json + ISA rows."""
import json

P = "/home/hatch/workspace/amd-tools/profiles/gfx1201.json"
prof = json.load(open(P))
cells = prof["cells"]
JOB = "job 20261212-181818-discovery-9070-emulated (rerun of job05; first attempt 20261212-181304 failed on a driver bug, no data banked)"
BASE = ("Grid protocol (2048^3, real Qwen4 operands, CPU FP64 anchor): "
        "operands quantized to the type's grid with kit semantics, dequantized to the carrier, "
        "GEMM on gfx1201 - " + JOB + ". ")

# (type, tf, err, extra note) — emulated cells; route carrier parsed from route string
EMU = [
 ("fp4_e2m1", 36.69, 1.0, "fp16 carrier. Plain unscaled e2m1 grid degenerates on real weights (operand rel-RMS 1.000) - GEMM result is uncorrelated with the anchor (err 1.0), same disease as house F4-X1."),
 ("fp6_e3m2", 36.626, 0.9979275664049391, "fp16 carrier. Plain unscaled e3m2 degenerates on real weights (operand rel-RMS 0.977)."),
 ("fp6_e2m3", 36.694, 1.0001478957843088, "fp16 carrier. Plain unscaled e2m3 degenerates on real weights (operand rel-RMS 1.000)."),
 ("fp8_e4m3_fnuz", 35.973, 0.04059285296136803, "fp16 carrier; kit registry layout (fnuz: no inf, single NaN encoding), vectorized quantizer."),
 ("fp8_e5m2_fnuz", 35.994, 0.06884590328667922, "fp16 carrier; kit registry layout (fnuz), vectorized quantizer."),
 ("fp16_arm_alt", 11.618, 0.0002705991950477954, "fp32 carrier; ARM alternate FP16 layout per kit registry."),
 ("tf32", 12.518, 0.0002705991950477954, "fp32 carrier. No native TF32 path exists in this stack (ROCm 7.2.4 headers do not define the TF32 math mode - job04); mantissa-rounded (10-bit) operands + FP32 carrier GEMM."),
 ("fp80_x87", 0.634, 0.0, "fp64 carrier; operands rounded through x87 80-bit longdouble - error indistinguishable from FP64 at this anchor."),
 ("fp128", 0.634, 0.0, "fp64 carrier; fp128-grid quantization is the identity on float64 data (53-bit significands < 112-bit), so the cell measures the FP64-carrier execution, honestly labeled."),
 ("decimal32", 0.633, 1.7291265288231617e-07, "fp64 carrier; decimal module, 7 significant digits."),
 ("decimal64", 0.632, 1.4814284975880615e-16, "fp64 carrier; decimal module, 16 significant digits."),
 ("decimal128", 0.634, 0.0, "fp64 carrier; decimal module, 34 significant digits - error indistinguishable from FP64 at this anchor."),
 ("int4", 36.295, 0.9252281810949601, "fp16 carrier; kit per-tensor symmetric int quantization - per-tensor int4 on full-range weights is coarse (operand rel-RMS 0.408); block-scaled int4 (B4-X1) is the viable form, see stage report Drop 8."),
 ("uint8", 35.846, 6.403917135732272, "fp16 carrier; kit per-tensor SYMMETRIC quantization applied to an unsigned type on signed weight data saturates half the range (operand rel-RMS 0.711, err 6.40) - measured as the kit defines the route; the semantics, not the card, produce this error."),
 ("int16", 11.423, 0.00026984636523356536, "fp32 carrier; kit per-tensor symmetric int quantization."),
 ("uint16", 35.822, 6.408538436326744, "fp16 carrier; same unsigned-symmetric saturation as uint8 (operand rel-RMS 0.711, err 6.41) - kit semantics measured as defined."),
 ("int32", 0.633, 4.1156887210052444e-09, "fp64 carrier (operand rel-RMS 1.37e-09 forced the fp64 carrier); kit per-tensor symmetric int quantization."),
 ("uint32", 35.765, 6.408509452383715, "fp16 carrier; same unsigned-symmetric saturation as uint8 (operand rel-RMS 0.711)."),
 ("int64", 0.633, 1.8941792727917564e-17, "fp64 carrier; kit per-tensor symmetric int quantization - error at the FP64 anchor's own noise floor."),
 ("uint64", 35.974, 6.408510456267619, "fp16 carrier; same unsigned-symmetric saturation as uint8 (operand rel-RMS 0.711)."),
 ("mxfp4", 36.096, 0.15790209779567813, "fp16 carrier; kit MXFP4 spec (e2m1 elements, block 32, E8M0 scales)."),
 ("mxint8", 35.719, 0.01122358946320042, "fp16 carrier; kit MXINT8 spec (int8 elements, block 32, E8M0 scales)."),
 ("mxfp8", 35.782, 0.03471372897848685, "fp16 carrier; e4m3 element variant (registry allows e4m3 or e5m2), block 32, E8M0 scales."),
 ("mxfp6", 35.983, 0.06885964941106702, "fp16 carrier; e3m2 element variant (registry allows e3m2 or e2m3), block 32, E8M0 scales."),
 ("nvfp4", 35.787, 0.1793022874784475, "fp16 carrier; kit block spec with FP8 E4M3 block scales (block 16). NVFP4's extra per-tensor FP32 scale is not expressible in the kit, so this error is an upper bound."),
 ("complex_fp16", 8.578, 0.0002597133878585021, "Components rounded to fp16, complex GEMM in the fp32 carrier (rocBLAS cgemm) - " + JOB + "."),
]
for name, tf, err, note in EMU:
    assert name not in cells, name
    cells[name] = {"status": "emulated", "measured": tf, "error": err,
                   "evidence": BASE + note}

NAT = [
 ("complex_fp32", 8.59, 1.1131391875166305e-06, "rocBLAS cgemm at 2048^3; operands composed from the two real operand matrices (A+iB, B+iA), graded vs the FP64 complex anchor."),
 ("complex_fp64", 0.636, 0.0, "rocBLAS zgemm at 2048^3; operands composed from the two real operand matrices, graded vs the FP64 complex anchor - error exactly 0.0 (exact accumulation on this data, same as the real fp64 cell)."),
]
for name, tf, err, note in NAT:
    assert name not in cells, name
    cells[name] = {"status": "native", "measured": tf, "error": err,
                   "evidence": BASE + note}

ISA = ["avx512_fp16_vector", "cpu_bf16_dot_vector", "cpu_int8_vnni_vector",
       "amx_tile_int8", "amx_tile_bf16",
       "neon_int8_vector", "neon_fp16_vector", "neon_fp32_vector", "neon_fp64_vector",
       "fp16_arm_alt_PLACEHOLDER", "arm_int8_dot_vector", "arm_bf16_dot_vector",
       "sve_fp32_vector", "sve_fp64_vector", "sme_za_tile_fp32",
       "mve_int8_vector", "mve_fp16_vector", "mve_fp32_vector"]
ISA = [t for t in ISA if not t.endswith("PLACEHOLDER")]
for name in ISA:
    assert name not in cells, name
    cells[name] = {"status": "absent",
                   "evidence": ("CPU-ISA composite type (x86/ARM vector or tile ISA feature), not a GPU data type: "
                                "gfx1201 exposes no such instruction path and no GPU library route exists for it - "
                                "labeled absent-with-reason per the stage's scope-expansion protocol (Dec 12, 5:43 PM). "
                                "The type is measured where it lives: the 9900X3D CPU row of this grid (x86 rows) - "
                                "ARM rows are absent on every device in this rig.")}

prof["source"] += (" Job05 emulated session cells + complex natives promoted Dec 12, ~6:35 PM EST "
                   "(successor stage coordinator); ISA-composite rows labeled absent-with-reason the same drop.")
json.dump(prof, open(P, "w"), indent=2)
print(f"cells now: {len(cells)}")
