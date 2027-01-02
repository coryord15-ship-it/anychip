#!/usr/bin/env python3
"""Battery session 2 — native FP8 shader lane, route 2: hand-written
SPIR-V assembly (SPV_EXT_shader_float8) via spirv-as, run through
the minimal Vulkan host built in the previous C1 job. Grades
native decode (all 256 codes) and native encode (directed probes)
against the definition / house RNE reference."""
import json, os, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

WORK = os.path.expanduser("~/battery-out/s2/c1native")
OUT = os.path.expanduser("~/battery-out")
os.makedirs(WORK, exist_ok=True)
res = {"boundary": {"device": "RX 9070 XT gfx1201 via RADV Vulkan",
                    "date": time.strftime("%H:%M:%S")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def sh(cmd, timeout=300, cwd=WORK):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

rc, out = sh("spirv-as --version 2>&1 | head -2")
res['spirv_as_version'] = out.strip()[:200]
beat(f"spirv-as: {res['spirv_as_version']}")

# ---- reference (same as previous job) ----
def e4m3fn_decode(code):
    s = -1.0 if code & 0x80 else 1.0
    e = (code >> 3) & 0xF; m = code & 0x7
    if e == 0xF and m == 0x7:
        return float('nan')
    if e == 0:
        return s * (m / 8.0) * 2.0 ** -6
    return s * (1.0 + m / 8.0) * 2.0 ** (e - 7)
DEC = [e4m3fn_decode(c) for c in range(256)]
MAGS = sorted(set(abs(v) for v in DEC if np.isfinite(v)))
CODE_OF = {}
for c in range(128):
    CODE_OF.setdefault(DEC[c], c)
def e4m3fn_encode_rne(x):
    if x != x:
        return 0x7F
    if np.isinf(x):
        return 0x7F if x > 0 else 0xFF
    sign = 0x80 if (x < 0 or (x == 0 and np.signbit(x))) else 0
    ax = abs(x)
    vals = np.array(MAGS)
    if ax >= vals[-1]:
        return sign | 0x7E
    i = int(np.searchsorted(vals, ax))
    lo = vals[i - 1] if i > 0 else 0.0
    hi = vals[i]
    d_lo, d_hi = ax - lo, hi - ax
    if d_hi < d_lo:
        pick = hi
    elif d_lo < d_hi:
        pick = lo
    else:
        pick = hi if CODE_OF[hi] % 2 == 0 else lo
    return sign | CODE_OF[pick]

probes = list(MAGS) + [-1.0, -288.0, 460.0, 464.0, 470.0, 500.0, 65520.0,
                       2.0 ** -10, 3.0 * 2.0 ** -10, 0.0, -0.0,
                       float('inf'), float('-inf'), float('nan')]
PN = len(probes)
np.arange(256, dtype=np.uint32).tofile(os.path.join(WORK, 'codes.bin'))
parr = np.zeros(256, dtype=np.float32)
parr[:PN] = np.array(probes, dtype=np.float32)
parr.tofile(os.path.join(WORK, 'probes.bin'))

SPVASM = f"""
OpCapability Shader
OpCapability ShaderFloat8EXT
OpExtension "SPV_EXT_shader_float8"
OpMemoryModel Logical GLSL450
OpEntryPoint GLCompute %main "main" %gid
OpExecutionMode %main LocalSize 64 1 1
OpDecorate %gid BuiltIn GlobalInvocationId
OpDecorate %SB_u32 Block
OpMemberDecorate %SB_u32 0 Offset 0
OpDecorate %arr_u32 ArrayStride 4
OpDecorate %SB_f32 Block
OpMemberDecorate %SB_f32 0 Offset 0
OpDecorate %arr_f32 ArrayStride 4
OpDecorate %codes_buf DescriptorSet 0
OpDecorate %codes_buf Binding 0
OpDecorate %dec_buf DescriptorSet 0
OpDecorate %dec_buf Binding 1
OpDecorate %probes_buf DescriptorSet 0
OpDecorate %probes_buf Binding 2
OpDecorate %enc_buf DescriptorSet 0
OpDecorate %enc_buf Binding 3
%void = OpTypeVoid
%bool = OpTypeBool
%u8 = OpTypeInt 8 0
%u32 = OpTypeInt 32 0
%i32 = OpTypeInt 32 1
%f32 = OpTypeFloat 32
%f8 = OpTypeFloat 8 E4M3
%v3u32 = OpTypeVector %u32 3
%ptr_in_v3 = OpTypePointer Input %v3u32
%arr_u32 = OpTypeRuntimeArray %u32
%arr_f32 = OpTypeRuntimeArray %f32
%SB_u32 = OpTypeStruct %arr_u32
%SB_f32 = OpTypeStruct %arr_f32
%ptr_sb_u32 = OpTypePointer StorageBuffer %SB_u32
%ptr_sb_f32 = OpTypePointer StorageBuffer %SB_f32
%ptr_el_u32 = OpTypePointer StorageBuffer %u32
%ptr_el_f32 = OpTypePointer StorageBuffer %f32
%fn = OpTypeFunction %void
%gid = OpVariable %ptr_in_v3 Input
%codes_buf = OpVariable %ptr_sb_u32 StorageBuffer
%dec_buf = OpVariable %ptr_sb_f32 StorageBuffer
%probes_buf = OpVariable %ptr_sb_f32 StorageBuffer
%enc_buf = OpVariable %ptr_sb_u32 StorageBuffer
%c0 = OpConstant %i32 0
%c256 = OpConstant %u32 256
%cpn = OpConstant %u32 {PN}
%main = OpFunction %void None %fn
%entry = OpLabel
%lid = OpLoad %v3u32 %gid
%i = OpCompositeExtract %u32 %lid 0
%lt256 = OpULessThan %bool %i %c256
OpBranchConditional %lt256 %dec_blk %enc_chk
%dec_blk = OpLabel
%cp = OpAccessChain %ptr_el_u32 %codes_buf %c0 %i
%cv = OpLoad %u32 %cp
%cv8 = OpUConvert %u8 %cv
%fv8 = OpBitcast %f8 %cv8
%fv32 = OpFConvert %f32 %fv8
%dp = OpAccessChain %ptr_el_f32 %dec_buf %c0 %i
OpStore %dp %fv32
OpBranch %enc_chk
%enc_chk = OpLabel
%ltpn = OpULessThan %bool %i %cpn
OpBranchConditional %ltpn %enc_blk %exit
%enc_blk = OpLabel
%pp = OpAccessChain %ptr_el_f32 %probes_buf %c0 %i
%pf = OpLoad %f32 %pp
%ef8 = OpFConvert %f8 %pf
%eu8 = OpBitcast %u8 %ef8
%eu32 = OpUConvert %u32 %eu8
%ep = OpAccessChain %ptr_el_u32 %enc_buf %c0 %i
OpStore %ep %eu32
OpBranch %exit
%exit = OpLabel
OpReturn
OpFunctionEnd
"""
open(os.path.join(WORK, 'native_asm.spvasm'), 'w').write(SPVASM)
rc, out = sh("spirv-as native_asm.spvasm -o native_asm.spv 2>&1")
res['spirv_as_rc'] = rc
if rc != 0:
    res['spirv_as_err'] = out[-600:]
    beat(f"spirv-as failed: {out[-300:]}")
else:
    beat("spirv-as assembled OK")
    rc, out = sh("./native_host native_asm.spv 1 2>&1", timeout=300)
    res['host_run_rc'] = rc
    res['host_out'] = out[-500:]
    beat(f"host: {out[-250:]}")
    if rc == 0 and os.path.exists(os.path.join(WORK, 'out.bin')):
        raw = open(os.path.join(WORK, 'out.bin'), 'rb').read()
        dec = np.frombuffer(raw[:1024], dtype=np.float32)
        enc = np.frombuffer(raw[1024:2048], dtype=np.uint32)
        mism = []
        for c in range(256):
            want, got = DEC[c], float(dec[c])
            ok = (got != got) if want != want else (got == want)
            if not ok:
                mism.append({'code': c, 'want': want, 'got': got})
        res['decode_exact'] = 256 - len(mism)
        res['decode_mismatches'] = mism[:20]
        beat(f"native decode {256 - len(mism)}/256 exact")
        emism = []
        for i, p in enumerate(probes):
            want, got = e4m3fn_encode_rne(p), int(enc[i]) & 0xFF
            if got != want:
                emism.append({'probe': str(p), 'want': want, 'got': got})
        res['encode_exact'] = f"{PN - len(emism)}/{PN}"
        res['encode_mismatches'] = emism
        beat(f"native encode {PN - len(emism)}/{PN} exact; {emism[:6]}")

with open(os.path.join(OUT, 's2_c1_spv.json'), 'w') as f:
    json.dump(res, f, indent=1, default=str)
print(json.dumps(res, indent=1, default=str)[:2000], flush=True)
beat("c1 spv route complete")
