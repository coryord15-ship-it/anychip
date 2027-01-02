import os, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import json, re, subprocess, time
OUT = os.path.expanduser("~/battery-out")
WORK = os.path.join(OUT, "s3", "c1work")
r = json.load(open(os.path.join(OUT, 's3_c1.json')))
print("354 mismatches vk/def/torch:", r['i354']['vulkan_vs_definition_mismatch'],
      r['i354']['torch_gpu_vs_definition_mismatch'], flush=True)
print("354 vk==def except:", [i for i, (a, b) in enumerate(zip(r['i354']['vulkan_codes'], r['i354']['definition_codes'])) if a != b], flush=True)
print("1916:", json.dumps(r['i1916']), flush=True)
print("447 ms:", json.dumps({k: v['ms'] for k, v in r['i447'].items()}), flush=True)
print("547:", json.dumps(r['i547']), flush=True)
print("546:", json.dumps(r['i546']), flush=True)
print("546 misalign:", json.dumps(r.get('i546_misalign'))[:300], flush=True)
print("546 health:", json.dumps(r.get('post_misalign_health')), flush=True)
print("1755 ms:", json.dumps({k: v['ms'] for k, v in r['i1755'].items()}), flush=True)
print("1754:", json.dumps(r['i1754']), flush=True)
print("1792:", json.dumps(r['i1792']), flush=True)
print("1860 exact:", r['i1860']['exact_match'], flush=True)
# ---- top-up legs at 2048x2048x512 (single-dispatch-safe shape) ----
def sh(cmd, timeout=600, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=WORK, env=e)
        return p.returncode, p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
def med(out):
    ds = [float(m.group(1)) for m in re.finditer(r"DISP ([0-9.]+)", out)]
    return sorted(ds)[len(ds) // 2] if ds else None
res = {}
M, N, K = 2048, 2048, 512
for nm, spv, env in (('nn', 'gemm_nn.spv', None), ('nt', 'gemm_nt.spv', None),
                     ('tn', 'gemm_tn.spv', None), ('tt', 'gemm_tt.spv', None),
                     ('f16', 'gemm_f16.spv', None),
                     ('rt2', 'gemm_rt2.spv', {'GEMM_DVX': '2', 'GEMM_DVY': '2'}),
                     ('t8x8', 'gemm_t8x8.spv', {'GEMM_LX': '8', 'GEMM_LY': '8'}),
                     ('t32x8', 'gemm_t32x8.spv', {'GEMM_LX': '32', 'GEMM_LY': '8'})):
    rc, out = sh(f"./vk_lab gemm {spv} {M} {N} {K} 8 0 - 0 0 0", env=env)
    m = med(out)
    res[nm] = {'ms': m, 'tf': 2.0 * M * N * K / (m * 1e-3) / 1e12 if m else None, 'rc': rc}
    print(f"TOPUP {nm} 2048x2048x512: ms={m} tf={res[nm]['tf']}", flush=True)
json.dump(res, open(os.path.join(OUT, 's3_c1b.json'), 'w'), indent=1)
print("c1b done", flush=True)
