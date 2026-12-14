#!/usr/bin/env python3
"""Promote job10l + job10m into gfx1036.json (full row) and record the
iGPU candidate runs into profiles/candidates.json."""
import json

P = "/home/hatch/workspace/amd-tools/profiles/gfx1036.json"
prof = json.load(open(P))
cells = prof["cells"]
J10L = "job 20261212-194448-discovery-igpu-torch"
J10M = "job 20261212-195102-discovery-igpu-complex"
TORCH = ("torch 2.5.1+rocm6.2 (venv-torch62) under HIP_VISIBLE_DEVICES=2 + HSA_OVERRIDE_GFX_VERSION=10.3.0 - "
         "the proven December route: torch's bundled hipBLAS/rocBLAS carries genuine gfx1030 tensile data. "
         "The direct rocBLAS-under-override route is walled (Drop 13: stock hipblasLt has no gfx1030 library; "
         "the from-source installs lack the gfx1030 tensile set; symlink sweep died at tensile_host.cpp:1175 "
        "hipErrorFileNotFound).")
BASE = f"Grid protocol (2048^3, real Qwen4 operands, CPU FP64 anchor), measured via {TORCH} "

# --- supersede the three backfilled cells ---
cells["fp32"] = {"status": "shimmed", "measured": 0.5172032514494912, "error": 7.853589786547005e-07,
    "evidence": BASE + f"({J10L}): torch fp32 matmul at 0.517 TF - supersedes the Dec iGPU-project backfill cell (0.5 TF, same route class) with a grid-protocol measurement. The HSA override is the shim."}
cells["fp16"] = {"status": "shimmed", "measured": 0.9882935611958588, "error": 0.00034096387848226367,
    "evidence": BASE + (f"({J10L}): torch fp16 matmul measured sane at 0.988 TF, rel-RMS err 3.41e-04 (fp16 output "
                        "rounding on top of the format's 2.71e-04 grid error - the same signature as the CPU's numpy "
                        "fp16 cell). SUPERSEDES the backfilled absent verdict, which rested on the closed project's "
                        "torch gate reporting maxerr 84.5625 - that gate does not reproduce in this session's stack "
                        "(venv-torch62); the in-session measurement stands.")}
cells["bf16"] = {"status": "shimmed", "measured": 0.2975828457695316, "error": 0.00263232729712448,
    "evidence": BASE + (f"({J10L}): torch bf16 matmul at 0.298 TF, err 2.63e-03 - a library conversion path (RDNA2 "
                        "has no bf16 hardware; rocBLAS converts), hence shimmed. SUPERSEDES the backfilled absent "
                        "(closed project's gate: maxerr 5.957 - does not reproduce here). Alternate route measured "
                        "in the same session: bf16-grid operands on the fp16 carrier, 0.989 TF, err 2.05e-03.")}

cells["fp64"] = {"status": "native", "measured": 0.03346830835513671, "error": 0.0,
    "evidence": BASE + f"({J10L}): torch fp64 matmul at 0.0335 TF, error exactly 0.0 - direct dgemm-class measurement on gfx1036."}

BROKEN = ("Native torch complex matmul on this arch is broken in this stack (" + J10L + " verbatim: complex64 err "
          "0.7837907074776698, complex128 err 0.7837907074773967 - identical deterministic error across precisions); "
          "measured via real/imag decomposition into four real GEMMs (" + J10M + ").")
cells["complex_fp32"] = {"status": "emulated", "measured": 0.5054913263136402, "error": 7.855015335866554e-07,
    "evidence": BASE + BROKEN}
cells["complex_fp64"] = {"status": "emulated", "measured": 0.03345799955297217, "error": 0.0,
    "evidence": BASE + BROKEN}
cells["complex_fp16"] = {"status": "emulated", "measured": 0.5053963416604332, "error": 0.00025971259628293324,
    "evidence": BASE + "Components rounded to fp16, complex product via real decomposition in the fp32 carrier (" + J10M + "). " + BROKEN}

EMU = [
 ("fp4_e2m1", 0.9891989354198774, 1.0, "fp16 carrier. Plain unscaled e2m1 degenerates on real weights (operand rel-RMS 1.000) - same verdict on every device."),
 ("fp6_e3m2", 0.9891215937621773, 0.9979275664049384, "fp16 carrier. Plain unscaled e3m2 degenerates on real weights (operand rel-RMS 0.977)."),
 ("fp6_e2m3", 0.989052412304374, 1.0001478957843084, "fp16 carrier. Plain unscaled e3m3 degenerates on real weights (operand rel-RMS 1.000)."),
 ("fp8_e4m3_fnuz", 0.9890000301376664, 0.04059346518932673, "fp16 carrier; kit registry layout (fnuz), vectorized quantizer."),
 ("fp8_e5m2_fnuz", 0.9890928472547061, 0.06884629249970588, "fp16 carrier; kit registry layout (fnuz), vectorized quantizer."),
 ("fp16_arm_alt", 0.516488200654004, 0.000270598361175202, "fp32 carrier; ARM alternate FP16 layout per kit registry."),
 ("fp8_e4m3", 0.9890293065758762, 0.034621108314758176, "fp16 carrier; per-tensor scaled FP8 grid (the type's real usage) - error matches the other devices' FP8 cells (3.46e-02)."),
 ("fp8_e5m2", 0.9892115970995347, 0.06902564212597008, "fp16 carrier; per-tensor scaled FP8 grid - error matches the other devices (6.90e-02)."),
 ("tf32", 0.5164385857989586, 0.000270598361175202, "fp32 carrier; mantissa-rounded operands (the stack reports HIPBLAS_TF32_TENSOR_OP_MATH unavailable)."),
 ("fp80_x87", 0.033510790622503006, 0.0, "fp64 carrier; operands rounded through x87 80-bit longdouble."),
 ("fp128", 0.03351563520407055, 0.0, "fp64 carrier; fp128-grid quantization is the identity on float64 data."),
 ("decimal32", 0.03352039914461481, 1.7291265288348076e-07, "fp64 carrier; decimal module, 7 significant digits."),
 ("decimal64", 0.03352037197624528, 1.4813290771782153e-16, "fp64 carrier; decimal module, 16 significant digits."),
 ("decimal128", 0.03351567971790408, 0.0, "fp64 carrier; decimal module, 34 significant digits."),
 ("int4", 0.9889665369744911, 0.92522915671593, "fp16 carrier; kit per-tensor symmetric int quantization."),
 ("int8", 0.9889029044246679, 0.07003199624730688, "fp16 carrier; kit per-tensor symmetric int quantization; no int8 GEMM route in torch ROCm for this arch."),
 ("uint8", 0.9892045172342806, 6.403921121798643, "fp16 carrier; kit per-tensor SYMMETRIC quantization of signed data into an unsigned grid saturates half the range (operand rel-RMS 0.711) - same trap on every device."),
 ("int16", 0.5164693913674633, 0.00026984597003603034, "fp32 carrier; kit per-tensor symmetric int quantization."),
 ("uint16", 0.9890213866973226, 6.408542954732598, "fp16 carrier; same unsigned-symmetric saturation as uint8 (operand rel-RMS 0.711)."),
 ("int32", 0.03351889308292286, 4.1156887202899425e-09, "fp64 carrier; kit per-tensor symmetric int quantization."),
 ("uint32", 0.9889254918967031, 6.408514861216123, "fp16 carrier; same unsigned-symmetric saturation as uint8."),
 ("int64", 0.033522222892375324, 1.8932399909496398e-17, "fp64 carrier; kit per-tensor symmetric int quantization."),
 ("uint64", 0.9890677409325702, 6.408515581699603, "fp16 carrier; same unsigned-symmetric saturation as uint8."),
 ("mxfp4", 0.988744302633039, 0.1579022508260469, "fp16 carrier; kit MXFP4 spec (e2m1 elements, block 32, E8M0 scales)."),
 ("mxint8", 0.9889732889273251, 0.011225505157687712, "fp16 carrier; kit MXINT8 spec (int8 elements, block 32, E8M0 scales)."),
 ("mxfp8", 0.9890860139536346, 0.03471427943340767, "fp16 carrier; e4m3 element variant, block 32, E8M0 scales."),
 ("mxfp6", 0.9890949484828989, 0.06886000215156912, "fp16 carrier; e3m2 element variant, block 32, E8M0 scales."),
 ("nvfp4", 0.9889697535041483, 0.17930263081881756, "fp16 carrier; kit block spec with FP8 E4M3 block scales (block 16); NVFP4's per-tensor FP32 scale is not expressible in the kit - error is an upper bound."),
]
for name, tf, err, note in EMU:
    assert name not in cells or name in ("fp32",), name
    cells[name] = {"status": "emulated", "measured": tf, "error": err, "evidence": BASE + f"({J10L}): " + note}

ISA = [
 ("cpu_int8_vnni_vector", 0.5164897611912993, 0.07002849292139754, "VNNI semantics: groups of 4 int8 multiply-accumulate into one int32 - emulated on the iGPU's fp32 carrier over int8-grid operands (no int8 GEMM route in torch ROCm for this arch)."),
 ("amx_tile_int8", 0.5165137679099094, 0.07002849292139754, "AMX tile semantics: int8 tile outer products accumulate into int32 tiles - fp32 carrier over int8-grid operands."),
 ("neon_int8_vector", 0.516695538460555, 0.07002849292139754, "NEON SDOT semantics: groups of 4 int8 dot into int32 lanes - fp32 carrier over int8-grid operands."),
 ("arm_int8_dot_vector", 0.5166696968166659, 0.07002849292139754, "ARM int8 dot-product semantics - fp32 carrier over int8-grid operands."),
 ("mve_int8_vector", 0.5167083763173268, 0.07002849292139754, "MVE integer-vector semantics - fp32 carrier over int8-grid operands."),
 ("neon_fp32_vector", 0.51666064117927, 7.853589786547005e-07, "NEON fp32 vector semantics, executed on the iGPU's fp32 GEMM carrier (torch)."),
 ("sve_fp32_vector", 0.5166459894179578, 7.853589786547005e-07, "SVE fp32 vector semantics (predicated vector FMA), executed on the fp32 carrier."),
 ("sme_za_tile_fp32", 0.5165117879754136, 7.853589786547005e-07, "SME ZA tile semantics: fp32 outer-product accumulation, executed on the fp32 carrier."),
 ("mve_fp32_vector", 0.5166654455354894, 7.853589786547005e-07, "MVE fp32 vector semantics, executed on the fp32 carrier."),
 ("avx512_fp16_vector", 0.5165216040048854, 0.000270598361175202, "AVX512-FP16 semantics: fp16 elements with fp32 accumulation; fp16-grid operands on the fp32 carrier."),
 ("neon_fp16_vector", 0.5165092428066849, 0.000270598361175202, "NEON fp16 vector semantics: fp16 elements, fp32 accumulation; fp16-grid operands on the fp32 carrier."),
 ("mve_fp16_vector", 0.5166568220148602, 0.000270598361175202, "MVE fp16 vector semantics: fp16 elements, fp32 accumulation; fp16-grid operands on the fp32 carrier."),
 ("cpu_bf16_dot_vector", 0.5167640103008716, 0.0020440243683165758, "AVX512-BF16 dot semantics: pairs of bf16 multiply-accumulate into fp32; bf16-grid operands on the fp32 carrier."),
 ("amx_tile_bf16", 0.5167467883664649, 0.0020440243683165758, "AMX tile semantics: bf16 tile outer products accumulate into fp32 tiles; bf16-grid operands on the fp32 carrier."),
 ("arm_bf16_dot_vector", 0.516801256600682, 0.0020440243683165758, "ARM bf16 dot-product semantics: bf16 elements accumulate into fp32; bf16-grid operands on the fp32 carrier."),
 ("neon_fp64_vector", 0.033512159473997286, 0.0, "NEON fp64 vector semantics, executed on the iGPU's fp64 GEMM carrier (torch)."),
 ("sve_fp64_vector", 0.03352219985490309, 0.0, "SVE fp64 vector semantics, executed on the fp64 carrier."),
]
for name, tf, err, note in ISA:
    assert name not in cells, name
    cells[name] = {"status": "emulated", "measured": tf, "error": err,
                   "evidence": "ISA-composite type measured as an EMULATION of its semantics (charter correction, Dec 12, 6:58 PM) - " + BASE + f"({J10L}): " + note}

prof["source"] += (f" Job10l + job10m promoted Dec 12, ~7:55 PM EST ({J10L}; {J10M}) - iGPU row complete at 52/52. "
                   "The three backfilled cells were all superseded by in-session measurements.")
json.dump(prof, open(P, "w"), indent=2)
print("gfx1036 cells now:", len(cells))

# --- candidates.json: gfx1036 runs ---
CP = "/home/hatch/workspace/amd-tools/profiles/candidates.json"
cand = json.load(open(CP))
cand["gfx1036"] = [
 {"name": "blk_int8el_b16_fp16", "spec": "blk_int8el_b16_fp16", "tf": 0.9893078777603741, "err": 0.006386407633175293, "route": "emulated dequant->fp16 GEMM (torch on gfx1036) (job10l)"},
 {"name": "B8-X2", "spec": "blk_int8el_b32_fp16", "tf": 0.9891833180293355, "err": 0.007459458207252387, "route": "emulated dequant->fp16 GEMM (torch on gfx1036) (job10l)"},
 {"name": "B8-X1", "spec": "blk_f8_e3m4_b32_fp16", "tf": 0.9887992072935734, "err": 0.015015872796796085, "route": "emulated dequant->fp16 GEMM (torch on gfx1036) (job10l) - house type"},
 {"name": "blk_f8_e4m3_b32_fp16", "spec": "blk_f8_e4m3_b32_fp16", "tf": 0.9889595288794862, "err": 0.030342259862685916, "route": "emulated dequant->fp16 GEMM (torch on gfx1036) (job10l)"},
 {"name": "blk_int4el_b16_fp16", "spec": "blk_int4el_b16_fp16", "tf": 0.9891725194436094, "err": 0.1159920104304888, "route": "emulated dequant->fp16 GEMM (torch on gfx1036) (job10l)"},
 {"name": "B4-X1", "spec": "blk_int4el_b32_fp16", "tf": 0.9886389092823119, "err": 0.13539490462067705, "route": "emulated dequant->fp16 GEMM (torch on gfx1036) (job10l)"},
 {"name": "F4-X1", "spec": "f4_e1m2", "tf": 0.9888398775494048, "err": 1.0, "route": "emulated dequant->fp16 GEMM (torch on gfx1036) (job10l) - house type, degenerate on real weights"},
 {"name": "f16_e4m11", "spec": "f16_e4m11", "tf": 0.5164891400843956, "err": 0.00024130004099429215, "route": "emulated dequant->fp32 GEMM (torch on gfx1036) (job10l)"},
]
json.dump(cand, open(CP, "w"), indent=2)
print("candidates gfx1036:", len(cand["gfx1036"]))
