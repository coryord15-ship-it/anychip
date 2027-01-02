#!/usr/bin/env python3
"""Battery session 3 - C1 legs (Vulkan FP8 harness, directed variants).
QUEUE order: 354, 447, 546, 547, 655, 708, then siblings 1755, 1754,
1792, 1860, 1916, and the record-based verdicts 1700, 1701, 1791.
The native-FP8 shader grading leg is NOT in this job (compiler wall,
session 2; stays QUEUED per Cory's staging call)."""
import base64, hashlib, json, os, re, shutil, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.join(OUT, "s3", "c1work")
ZB = os.path.expanduser("~/fp8-2000-run-zb/c1_vulkan")
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(OUT, "s3", "refs"))
res = {"boundary": {"device": "RX 9070 XT gfx1201 via RADV Vulkan "
                    "(device selected by name in the host)",
                    "stack": "glslangValidator 15.1.0, SPIRV-Tools v2025.1, "
                             "RADV (vulkaninfo apiVersion 1.4.318)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z"),
                    "counting_basis": "tops_v1"}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def sh(cmd, timeout=300, cwd=WORK, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd, env=e)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
def med_disp(out):
    ds = [float(m.group(1)) for m in re.finditer(r"DISP ([0-9.]+)", out)]
    return sorted(ds)[len(ds) // 2] if ds else None, ds
def tf_of(ms, M, N, K):
    return 2.0 * M * N * K / (ms * 1e-3) / 1e12 if ms else None

beat("setup: copy harness, write lab host, build")
for f in os.listdir(ZB):
    if f.endswith(('.comp', '.glsl', '.c', '.sh')):
        shutil.copy(os.path.join(ZB, f), os.path.join(WORK, f))
with open(os.path.join(WORK, 'vk_lab.c'), 'wb') as f:
    f.write(base64.b64decode("TRAINING_PAYLOAD payloads/da1f291b23711139.b64.txt"))
rc, out = sh("gcc -O2 -Wall -o vk_lab vk_lab.c -lvulkan -lm 2>&1 | head -20; "
             "gcc -O2 -Wall -o vk_host vk_host.c -lvulkan -lm 2>&1 | head -5")
res['build_rc'] = rc
beat(f"hosts built rc={rc}: {out[-200:]}")

HDR = """#version 450
#extension GL_GOOGLE_include_directive : enable
layout(local_size_x = %d, local_size_y = %d) in;
layout(std430, binding = 0) readonly buffer A { uint a[]; };
layout(std430, binding = 1) readonly buffer B { uint b[]; };
layout(std430, binding = 2) readonly buffer L { float lut[256]; };
layout(std430, binding = 3) writeonly buffer C { float c[]; };
layout(std430, binding = 4) readonly buffer P { uint M, N, K; float sA, sB; };
#include "fp8_common.glsl"
"""
BODY = """
void main() {
    uint col = gl_GlobalInvocationID.x;
    uint row = gl_GlobalInvocationID.y;
    if (row >= M || col >= N) return;
    float acc = 0.0;
    uint wordsA = %s, wordsB = %s;
    for (uint k = 0u; k < K; k++) {
        uint ca = unpack_code(a[%s], k %% 4u);
        uint cb = unpack_code(b[%s], %s);
        acc += %s;
    }
    c[row * N + col] = acc * sA * sB;
}
"""
DEC = "fp8_decode(ca, lut) * fp8_decode(cb, lut)"
def gemm_src(lx, ly, aread, bread, bidx, acc=DEC):
    return (HDR % (lx, ly)) + (BODY % (aread[0], bread[0], aread[1], bread[1], bidx, acc))
ORIENT = {
    'nn': gemm_src(16, 16, ("(K + 3u) / 4u", "row * wordsA + k / 4u"),
                   ("(N + 3u) / 4u", "k * wordsB + col / 4u"), "col % 4u"),
    'nt': gemm_src(16, 16, ("(K + 3u) / 4u", "row * wordsA + k / 4u"),
                   ("(K + 3u) / 4u", "col * wordsB + k / 4u"), "k % 4u"),
    'tn': gemm_src(16, 16, ("(M + 3u) / 4u", "k * wordsA + row / 4u"),
                   ("(N + 3u) / 4u", "k * wordsB + col / 4u"), "col % 4u"),
    'tt': gemm_src(16, 16, ("(M + 3u) / 4u", "k * wordsA + row / 4u"),
                   ("(K + 3u) / 4u", "col * wordsB + k / 4u"), "k % 4u"),
}
# TN/TT read A by row index inside unpack: index expr must use row%4 for A.
ORIENT['tn'] = ORIENT['tn'].replace("unpack_code(a[k * wordsA + row / 4u], k % 4u)",
                                   "unpack_code(a[k * wordsA + row / 4u], row % 4u)")
ORIENT['tt'] = ORIENT['tt'].replace("unpack_code(a[k * wordsA + row / 4u], k % 4u)",
                                   "unpack_code(a[k * wordsA + row / 4u], row % 4u)")
PUSH_HDR = """#version 450
#extension GL_GOOGLE_include_directive : enable
layout(local_size_x = 16, local_size_y = 16) in;
layout(std430, binding = 0) readonly buffer A { uint a[]; };
layout(std430, binding = 1) readonly buffer B { uint b[]; };
layout(std430, binding = 2) readonly buffer L { float lut[256]; };
layout(std430, binding = 3) writeonly buffer C { float c[]; };
layout(push_constant) uniform P { uint M, N, K; float sA, sB; };
#include "fp8_common.glsl"
"""
ORIENT['push'] = PUSH_HDR + (BODY % ("(K + 3u) / 4u", "(N + 3u) / 4u",
                             "row * wordsA + k / 4u", "k * wordsB + col / 4u",
                             "col % 4u", DEC))
F16_ACC = "float(fp8_decode(ca, lut)) * float(fp8_decode(cb, lut))"
F16T = (HDR % (16, 16)).replace('#include "fp8_common.glsl"',
        '#extension GL_EXT_shader_explicit_arithmetic_types_float16 : enable\n'
        '#include "fp8_common.glsl"') + \
    (BODY % ("(K + 3u) / 4u", "(N + 3u) / 4u", "row * wordsA + k / 4u",
             "k * wordsB + col / 4u", "col % 4u",
             "float(float16_t(fp8_decode(ca, lut)) * float16_t(fp8_decode(cb, lut)))"))
ORIENT['f16'] = F16T
BF16T = (HDR % (16, 16)).replace('#include "fp8_common.glsl"',
        '#extension GL_KHR_shader_bfloat16 : enable\n'
        '#include "fp8_common.glsl"') + \
    (BODY % ("(K + 3u) / 4u", "(N + 3u) / 4u", "row * wordsA + k / 4u",
             "k * wordsB + col / 4u", "col % 4u",
             "float(bfloat16_t(fp8_decode(ca, lut)) * bfloat16_t(fp8_decode(cb, lut)))"))
ORIENT['bf16'] = BF16T
RT = (HDR % (16, 16)) + """
void main() {
    uint col = gl_GlobalInvocationID.x * 2u;
    uint row = gl_GlobalInvocationID.y * 2u;
    uint wordsA = (K + 3u) / 4u, wordsB = (N + 3u) / 4u;
    for (uint dr = 0u; dr < 2u; dr++) for (uint dc = 0u; dc < 2u; dc++) {
        uint r = row + dr, co = col + dc;
        if (r >= M || co >= N) continue;
        float acc = 0.0;
        for (uint k = 0u; k < K; k++) {
            uint ca = unpack_code(a[r * wordsA + k / 4u], k % 4u);
            uint cb = unpack_code(b[k * wordsB + co / 4u], co % 4u);
            acc += fp8_decode(ca, lut) * fp8_decode(cb, lut);
        }
        c[r * N + co] = acc * sA * sB;
    }
}
"""
ORIENT['rt2'] = RT
for nm, src in ORIENT.items():
    open(os.path.join(WORK, f'gemm_{nm}.comp'), 'w').write(src)
for lx, ly in ((8, 8), (32, 8), (16, 32)):
    open(os.path.join(WORK, f'gemm_t{lx}x{ly}.comp'), 'w').write(
        gemm_src(lx, ly, ("(K + 3u) / 4u", "row * wordsA + k / 4u"),
                 ("(N + 3u) / 4u", "k * wordsB + col / 4u"), "col % 4u"))
open(os.path.join(WORK, 'trivial.comp'), 'w').write(
    "#version 450\nlayout(local_size_x = 64) in;\nvoid main() { }\n")
comp = {}
allsh = ['fp8_gemm', 'fp8_convert', 'fp8_accum', 'trivial'] + \
        [f'gemm_{nm}' for nm in ORIENT] + ['gemm_t8x8', 'gemm_t32x8', 'gemm_t16x32']
for s in allsh:
    rc, out = sh(f"glslangValidator -V {s}.comp -I. -o {s}.spv 2>&1")
    comp[s] = (rc == 0 and os.path.exists(os.path.join(WORK, s + '.spv')))
    if not comp[s]:
        res.setdefault('shader_compile_fail', {})[s] = out[-300:]
res['shader_compile'] = comp
beat(f"shaders compiled: {sum(comp.values())}/{len(comp)} "
     f"(bf16: {comp.get('gemm_bf16')})")

beat("stock harness sanity")
rc, out = sh("./vk_host 0", timeout=300)
res['vk_host_pass'] = 'HOST PASS' in out
beat(f"vk_host HOST PASS: {res['vk_host_pass']}")

def run_gemm(spv, M, N, K, reps, push=0, combine=0, misalign=0, reqsub=0,
             env=None, timeout=600, dump='-'):
    cmd = (f"./vk_lab gemm {spv} {M} {N} {K} {reps} {push} {dump} "
           f"{combine} {misalign} {reqsub}")
    rc, out = sh(cmd, timeout=timeout, env=env)
    m, ds = med_disp(out)
    lim = re.search(r"LIMITS .*", out)
    return rc, out, m, ds, (lim.group(0) if lim else None)

# ---------- #354 denormals ----------
beat("#354 denormal test set")
import torch
import s3quant
sub = [m * 2.0 ** -9 for m in range(0, 9)]                    # subnormal grid
mid = [(m + 0.5) * 2.0 ** -9 for m in range(0, 8)]            # midpoints
probes354 = sorted(set(sub + mid + [2.0 ** -10, 2.0 ** -11, 3 * 2.0 ** -11,
                                    2.0 ** -6, 2.0 ** -7, 1e-30, 1e-40, 1e-45,
                                    0.0, 1.0, -2.0 ** -9, -3 * 2.0 ** -10]))
probes354 = np.array(probes354, dtype=np.float32)
probes354.tofile(os.path.join(WORK, 'p354.bin'))
rc, out = sh(f"./vk_lab convert fp8_convert.spv p354.bin o354.bin", timeout=300)
n = len(probes354)
raw = open(os.path.join(WORK, 'o354.bin'), 'rb').read()
codes_vk = np.frombuffer(raw[:((n + 3) // 4) * 4], dtype=np.uint8)[:n]
rt_vk = np.frombuffer(raw[((n + 3) // 4) * 4: ((n + 3) // 4) * 4 + n * 4],
                      dtype=np.float32)
def torch_codes(vals, dev):
    pv = torch.tensor(vals, dtype=torch.float32, device=dev)
    return [int(cc) for cc in pv.to(torch.float8_e4m3fn).view(torch.uint8).cpu().tolist()]
_defc, _defd, _defk = s3quant.encode_vec('E4M3FN', probes354.astype(np.float64))
res['i354'] = {
    'probes': [float(v) for v in probes354],
    'vulkan_codes': [int(cc) for cc in codes_vk],
    'definition_codes': [int(cc) for cc in _defc],
    'torch_gpu_codes': torch_codes(probes354, 'cuda'),
    'torch_cpu_codes': torch_codes(probes354, 'cpu'),
    'vulkan_roundtrip': [float(v) for v in rt_vk],
    'vulkan_vs_definition_mismatch': int(np.sum(codes_vk != _defc)),
    'torch_gpu_vs_definition_mismatch': int(np.sum(
        np.array(torch_codes(probes354, 'cuda')) != _defc)),
}
beat(f"#354: vk vs def mismatches {res['i354']['vulkan_vs_definition_mismatch']}, "
     f"torch-gpu vs def {res['i354']['torch_gpu_vs_definition_mismatch']}")

# ---------- #1916 lane identity ----------
beat("#1916 lane identity sweep")
rng = np.random.default_rng(11)
mags = np.array(sorted(set(abs(v) for v in
                    [s3quant.decode_vec('E4M3FN', np.array([cc]))[0]
                     for cc in range(128)] if np.isfinite(v))))
mids = (mags[:-1] + mags[1:]) / 2
probe1916 = np.concatenate([
    mags, mids, -mags[1:], -mids,
    rng.standard_normal(20000).astype(np.float32) * 0.05,
    rng.standard_normal(5000).astype(np.float32) * 3.0,
    np.array([0.0, -0.0, 448.0, 464.0, 464.1, 500.0, 65520.0,
              float('inf'), -float('inf'), float('nan')], dtype=np.float32),
]).astype(np.float32)
probe1916.tofile(os.path.join(WORK, 'p1916.bin'))
rc, out = sh(f"./vk_lab convert fp8_convert.spv p1916.bin o1916.bin", timeout=600)
n = len(probe1916)
raw = open(os.path.join(WORK, 'o1916.bin'), 'rb').read()
codes_vk = np.frombuffer(raw[:((n + 3) // 4) * 4], dtype=np.uint8)[:n].astype(np.int64)
_fin = np.isfinite(probe1916)
_defc = np.zeros(n, dtype=np.int64)
_defc[_fin], _, _ = s3quant.encode_vec('E4M3FN', probe1916[_fin].astype(np.float64))
_defc[~_fin] = [int(cc) for cc in torch.tensor(
    probe1916[~_fin], dtype=torch.float32).to(torch.float8_e4m3fn)
    .view(torch.uint8).tolist()]
tc = np.array(torch_codes(probe1916, 'cuda'), dtype=np.int64)
def first_div(a, b, vals):
    idx = np.where(a != b)[0]
    if len(idx) == 0:
        return None
    j = idx[np.argmin(np.abs(vals[idx]))]
    return {'value': float(vals[j]), 'a': int(a[j]), 'b': int(b[j]),
            'count': int(len(idx))}
res['i1916'] = {
    'n': int(n),
    'vulkan_vs_definition': first_div(codes_vk, _defc, probe1916),
    'torch_gpu_vs_definition': first_div(tc, _defc, probe1916),
    'vulkan_vs_torch_gpu': first_div(codes_vk, tc, probe1916),
}
beat(f"#1916: {res['i1916']}")

# ---------- #447 orientations ----------
beat("#447 orientation ranking")
O = {}
for nm in ('nn', 'nt', 'tn', 'tt'):
    for S in (1024, 2048):
        reps = 12 if S == 1024 else 6
        rc, out, m, ds, lim = run_gemm(f'gemm_{nm}.spv', S, S, S, reps)
        O[f'{nm}_{S}'] = {'ms': m, 'tf': tf_of(m, S, S, S)}
        beat(f"  {nm} {S}^3: {O[f'{nm}_{S}']['tf']:.2f} TF" if m else f"  {nm} {S} FAILED rc={rc}")
res['i447'] = O
res['i447_rocm_record'] = {'source': 'settlement, torch lane, stamped ~2523 MHz',
    '2048': {'NN': 110.64, 'NT': 111.71, 'TN': 108.46, 'TT': 38.25}}

# ---------- #547 push constants ----------
beat("#547 push vs descriptor")
P = {}
for S in (512, 2048):
    rc, out, m0, _, _ = run_gemm('gemm_nn.spv', S, S, S, 12, push=0)
    rc, out, m1, _, _ = run_gemm('gemm_push.spv', S, S, S, 12, push=1)
    P[str(S)] = {'descriptor_ms': m0, 'push_ms': m1,
                 'delta_pct': (m1 - m0) / m0 * 100 if m0 and m1 else None}
    beat(f"  {S}^3: descriptor {m0} ms, push {m1} ms")
res['i547'] = P

# ---------- #546 arrangements ----------
beat("#546 arrangements")
rc, out, m_base, _, limline = run_gemm('gemm_nn.spv', 1024, 1024, 1024, 10)
rc, out, m_comb, _, _ = run_gemm('gemm_nn.spv', 1024, 1024, 1024, 10, combine=1)
res['i546'] = {'limits_line': limline, 'separate_ms': m_base, 'combined_ms': m_comb}
beat(f"  separate {m_base} ms, combined {m_comb} ms; {limline}")
align = None
mm = re.search(r"minStorageBufferOffsetAlignment=(\d+)", limline or "")
if mm: align = int(mm.group(1))
res['i546_misalign'] = {'alignment': align}
if align and align > 2:
    rc, out = sh("./vk_lab gemm gemm_nn.spv 256 256 256 1 0 - 1 2 0", timeout=90)
    res['i546_misalign'] = {'alignment': align, 'offset_plus_bytes': 2,
                            'rc': rc, 'tail': out[-400:]}
    beat(f"  misalign probe rc={rc}")
    rc2, out2 = sh("./vk_host 0", timeout=300)
    res['post_misalign_health'] = {'vk_host_pass': 'HOST PASS' in out2}
    beat(f"  post-misalign health: HOST PASS {'HOST PASS' in out2}")
else:
    res['i546_misalign']['skipped'] = 'alignment <= 2, no sub-alignment offset exists'

# ---------- #655 / #708 cold decomposition ----------
beat("#655/#708 cold decomposition")
C = {}
for tag, args in (('cold_nocache', './vk_lab cold gemm_nn.spv - 0'),
                  ('cold_cache_save', './vk_lab cold gemm_nn.spv pcache.bin 0'),
                  ('cold_cache_load', './vk_lab cold gemm_nn.spv pcache.bin 0'),
                  ('cold_prewarm', './vk_lab cold gemm_nn.spv - 1')):
    rc, out = sh(args, timeout=300)
    C[tag] = {k: v for k, v in re.findall(r"(\w+) ms ([0-9.]+)", out)}
    C[tag]['first_second'] = re.findall(r"FIRST ms ([0-9.]+) SECOND ms ([0-9.]+)", out)
    C[tag]['cache'] = re.findall(r"CACHE (loaded=\d+ bytes=\d+|saved bytes=\d+)", out)
    beat(f"  {tag}: {C[tag]}")
res['i655_708'] = C

# ---------- #1755 tile sizes ----------
beat("#1755 tile/workgroup variants")
Tv = {}
for nm, env in (('t8x8', {'GEMM_LX': '8', 'GEMM_LY': '8'}),
                ('nn16x16', {'GEMM_LX': '16', 'GEMM_LY': '16'}),
                ('t32x8', {'GEMM_LX': '32', 'GEMM_LY': '8'}),
                ('t16x32', {'GEMM_LX': '16', 'GEMM_LY': '32'}),
                ('rt2', {'GEMM_LX': '16', 'GEMM_LY': '16',
                         'GEMM_DVX': '2', 'GEMM_DVY': '2'})):
    spv = 'gemm_nn.spv' if nm == 'nn16x16' else f'gemm_{nm}.spv'
    for S in (1024, 2048):
        reps = 12 if S == 1024 else 6
        rc, out, m, ds, _ = run_gemm(spv, S, S, S, reps, env=env)
        Tv[f'{nm}_{S}'] = {'ms': m, 'tf': tf_of(m, S, S, S)}
        beat(f"  {nm} {S}^3: {Tv[f'{nm}_{S}']['tf']}" if m else f"  {nm} {S} FAIL rc={rc}")
res['i1755'] = Tv

# ---------- #1754 subgroup size ----------
beat("#1754 subgroup size control")
SG = {'limits_line': limline}
for req in (32, 64):
    rc, out, m, ds, _ = run_gemm('gemm_nn.spv', 1024, 1024, 1024, 8, reqsub=req)
    SG[f'req{req}'] = {'rc': rc, 'ms': m, 'tf': tf_of(m, 1024, 1024, 1024),
                       'pipefail': 'PIPEFAIL' in out}
    beat(f"  reqsub {req}: rc={rc} ms={m}")
res['i1754'] = SG

# ---------- #1792 fp16/bf16 emulation variants + native anchor ----------
beat("#1792 emulation variants")
E = {}
for nm in ('f16', 'bf16'):
    if comp.get(f'gemm_{nm}'):
        for S in (1024, 2048):
            reps = 12 if S == 1024 else 6
            rc, out, m, ds, _ = run_gemm(f'gemm_{nm}.spv', S, S, S, reps)
            E[f'{nm}_{S}'] = {'ms': m, 'tf': tf_of(m, S, S, S)}
            beat(f"  {nm} {S}^3: {E[f'{nm}_{S}']['tf']}")
    else:
        E[nm] = 'shader did not compile on this stack'
# native matrix FP8 anchor (torch _scaled_mm, 2048^3 NN, loop median)
qa = (torch.randn(2048, 2048, device='cuda') * 0.05).to(torch.float8_e4m3fn)
qb = (torch.randn(2048, 2048, device='cuda') * 0.05).to(torch.float8_e4m3fn)
sa = torch.tensor(1.0, device='cuda'); sb = torch.tensor(1.0, device='cuda')
for _ in range(3):
    torch._scaled_mm(qa, qb.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
torch.cuda.synchronize()
ts = []
for _ in range(20):
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record(); torch._scaled_mm(qa, qb.t(), scale_a=sa, scale_b=sb, out_dtype=torch.float32)
    e.record(); torch.cuda.synchronize()
    ts.append(s.elapsed_time(e))
E['native_scaled_mm_2048_NN_tf'] = 2 * 2048 ** 3 / (sorted(ts)[10] * 1e-3) / 1e12
beat(f"  native _scaled_mm 2048^3 NN: {E['native_scaled_mm_2048_NN_tf']:.1f} TF")
res['i1792'] = E

# ---------- #1860 reproducibility ----------
beat("#1860 reproducibility")
hashes = []
for i in range(5):
    rc, out, m, ds, _ = run_gemm('gemm_nn.spv', 512, 512, 512, 1,
                                 dump=f'dump{i}.bin')
    h = hashlib.sha256(open(os.path.join(WORK, f'dump{i}.bin'), 'rb').read()).hexdigest()
    hashes.append(h)
res['i1860'] = {'hashes': hashes, 'exact_match': len(set(hashes)) == 1,
                'runs': 5}
beat(f"  5 runs, unique hashes: {len(set(hashes))}")

# ---------- #1793 / #1700 disassembly ----------
beat("#1793/#1700 disassembly")
D = {}
for s in ('fp8_gemm', 'fp8_convert', 'fp8_accum', 'gemm_f16'):
    rc, out = sh(f"spirv-dis {s}.spv 2>/dev/null | grep -c '='")
    rc2, ops = sh(f"spirv-dis {s}.spv 2>/dev/null | grep -oE 'Op[A-Za-z0-9]+' | "
                  "sort | uniq -c | sort -rn | head -18")
    coop = sh(f"spirv-dis {s}.spv 2>/dev/null | grep -c CooperativeMatrix")[1]
    D[s] = {'assign_lines': out.strip(), 'top_ops': ops.strip(),
            'coopmat_mentions': coop.strip()}
res['i1793_1700'] = D
beat("disassembly counted")

with open(os.path.join(OUT, 's3_c1.json'), 'w') as f:
    json.dump(res, f, indent=1, default=str)
print("SUMMARY 447:", json.dumps({k: (round(v['tf'], 2) if v['tf'] else None)
                                 for k, v in O.items()}), flush=True)
print("SUMMARY 1755:", json.dumps({k: (round(v['tf'], 2) if v['tf'] else None)
                                   for k, v in Tv.items()}), flush=True)
beat("s3 c1 complete")
