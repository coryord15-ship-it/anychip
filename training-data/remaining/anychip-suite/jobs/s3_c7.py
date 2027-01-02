#!/usr/bin/env python3
"""Battery session 3 - C7: feature-chain fix + GUARDED retest of the
iGPU Vulkan lane, then (only if the lane lands and the box is
healthy) the C7 items #1876/#1939 (timing curve on the fixed host)
and #1875 (FP8-via-FP16 accuracy vs native FP8 on the 9070).
If the Vulkan lane faults again: wall recorded, no blind retry -
the build's second vehicle (raw-HIP single-device) gets one
guarded attempt instead. Health checks bracket every risky step."""
import base64, json, os, re, shutil, subprocess, sys, time
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import numpy as np

OUT = os.path.expanduser("~/battery-out")
WORK = os.path.join(OUT, "s3", "c7work")
ZB = os.path.expanduser("~/fp8-2000-run-zb/c7_igpu")
os.makedirs(WORK, exist_ok=True)
sys.path.insert(0, os.path.join(OUT, "s3", "refs"))
res = {"boundary": {"device": "iGPU gfx1036 (AMD Radeon Graphics, "
                    "RADV RAPHAEL_MENDOCINO) via Vulkan; native-FP8 "
                    "comparison arm on RX 9070 XT gfx1201",
                    "stack": "RADV, glslangValidator 15.1.0, ROCm 7.2.4",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def sh(cmd, timeout=120, cwd=WORK, env=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, cwd=cwd, env=e)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

def health(tag):
    h = {}
    rc, out = sh("vulkaninfo --summary 2>/dev/null | grep -c deviceName", timeout=60, cwd="/tmp")
    h['vulkan_devices'] = out.strip()
    rc, out = sh("rocm-smi --showuse 2>&1 | grep -c 'GPU use'", timeout=60, cwd="/tmp")
    h['rocm_smi_gpus'] = out.strip()
    try:
        import torch
        a = torch.randn(256, 256, device='cuda')
        b = (a @ a).sum().item()
        h['torch_9070_gemm'] = 'ok' if np.isfinite(b) else 'nonfinite'
    except Exception as ex:
        h['torch_9070_gemm'] = f'ERR {str(ex)[:120]}'
    res.setdefault('health', {})[tag] = h
    beat(f"health[{tag}]: {h}")
    return h.get('torch_9070_gemm') == 'ok'

def _run_dist(dname, gen, S, torch, beat):
    import s3quant
    A = gen(S * S).reshape(S, S).astype(np.float64)
    B = gen(S * S).reshape(S, S).astype(np.float64)
    def q8(X):
        s = np.max(np.abs(X)) / 448.0
        codes, deq, _ = s3quant.encode_vec('E4M3FN', X / s)
        return codes, deq * s, s
    ca, da, sa = q8(A)
    cb, db, sb = q8(B)
    da.astype(np.float16).tofile(os.path.join(WORK, 'a16.bin'))
    db.astype(np.float16).tofile(os.path.join(WORK, 'b16.bin'))
    rc, out = sh(f"./igpu_host_fixed -1 {S}", timeout=300,
                 env={'C7_AFILE': 'a16.bin', 'C7_BFILE': 'b16.bin',
                      'C7_CFILE': 'c_igpu.bin'})
    cig = np.fromfile(os.path.join(WORK, 'c_igpu.bin'), dtype=np.float32).reshape(S, S)
    qa = torch.tensor(ca, dtype=torch.int64, device='cuda').to(torch.uint8).view(torch.float8_e4m3fn)
    qb = torch.tensor(cb, dtype=torch.int64, device='cuda').to(torch.uint8).view(torch.float8_e4m3fn)
    cnat = torch._scaled_mm(qa, qb.t().contiguous().t(),
                            scale_a=torch.tensor(float(sa), device='cuda'),
                            scale_b=torch.tensor(float(sb), device='cuda'),
                            out_dtype=torch.float32).cpu().numpy()
    ref = (da @ db)
    def rl2(x):
        return float(np.sqrt(np.sum((x - ref) ** 2) / np.sum(ref ** 2)))
    out_rec = {'igpu_rel_l2': rl2(cig), 'native_rel_l2': rl2(cnat),
               'host_out_tail': out[-200:]}
    beat(f"  #1875 {dname}: igpu {out_rec['igpu_rel_l2']:.3e} "
         f"native {out_rec['native_rel_l2']:.3e}")
    return out_rec

beat("setup")
for f in ('igpu_fp16_gemm.comp', 'raw_hip_igpu.cu', 'build_hip.sh'):
    shutil.copy(os.path.join(ZB, f), os.path.join(WORK, f))
with open(os.path.join(WORK, 'igpu_host_fixed.c'), 'wb') as f:
    f.write(base64.b64decode("TRAINING_PAYLOAD payloads/d4e3ac4649ba781c.b64.txt"))
rc, out = sh("glslangValidator -V igpu_fp16_gemm.comp -o igpu_fp16_gemm.spv 2>&1; "
             "gcc -O2 -Wall -o igpu_host_fixed igpu_host_fixed.c -lvulkan -lm 2>&1 | head; "
             "bash build_hip.sh 2>&1 | tail -2")
res['build_tail'] = out[-500:]
beat(f"build: {out[-200:]}")

beat("baseline health")
health('baseline')

# ---------- guarded retest: ONE dispatch, then stop ----------
beat("GUARDED RETEST: single dispatch on the iGPU (fixed host)")
rc, out = sh("./igpu_host_fixed", timeout=90, env={'C7_GUARD': '1'})
res['retest'] = {'rc': rc, 'out': out[-1500:]}
beat(f"retest rc={rc}: {[l for l in out.splitlines() if any(k in l for k in ('SELECTED','FEATURES','DEVICE CREATED','PIPELINE','FIRST DISPATCH','GEMM','GUARD','WALL'))]}")
healthy = health('post_retest')
landed = (rc == 0 and 'FIRST DISPATCH RETURNED' in out and 'PASS' in out)
res['vulkan_lane_landed'] = bool(landed and healthy)

if res['vulkan_lane_landed']:
    beat("lane landed; running C7 items")
    # ---- #1876 + #1939: timing curve over sizes ----
    curve = {}
    for S in (64, 128, 256, 512, 1024, 2048):
        rc, out = sh(f"./igpu_host_fixed -1 {S}", timeout=600)
        m = re.search(r"timing: ([0-9.]+) ms/dispatch -> ([0-9.]+) GFLOP/s", out)
        curve[str(S)] = {'ms': float(m.group(1)), 'gflops': float(m.group(2))} if m else {'raw': out[-200:]}
        beat(f"  S={S}: {curve[str(S)]}")
    res['i1876_1939_curve'] = curve
    health('post_curve')
    # ---- #1875: FP8-via-FP16 accuracy, iGPU lane vs native 9070 ----
    import torch
    import s3quant
    A5 = {}
    rng = np.random.default_rng(5)
    dists = {
        'normal_0.05': lambda n: rng.standard_normal(n) * 0.05,
        'normal_1.0': lambda n: rng.standard_normal(n),
        'heavy_tail': lambda n: np.sign(rng.standard_normal(n)) * np.abs(rng.standard_normal(n)) ** 3 * 0.1,
        'lognormal': lambda n: rng.lognormal(-2.0, 1.0, n) * np.where(rng.random(n) < 0.5, -1, 1),
    }
    S = 512
    for dname, gen in dists.items():
        try:
            A5[dname] = _run_dist(dname, gen, S, torch, beat)
        except Exception as ex:
            A5[dname] = {'error': str(ex)[:300]}
            beat(f"  #1875 {dname}: ERROR {str(ex)[:150]}")
    res['i1875'] = A5
    health('final')
else:
    beat("Vulkan lane did NOT land - recording wall; raw-HIP guarded attempt")
    res['vulkan_wall'] = res['retest']['out']
    rc, out = sh("rocminfo 2>/dev/null | grep -E '^  Name:' ", timeout=60, cwd="/tmp")
    archs = [l.split('Name:')[1].strip() for l in out.splitlines()]
    gpus = [a for a in archs if a.startswith('gfx')]
    res['hip_gpu_order'] = gpus
    if 'gfx1036' in gpus:
        ordinal = gpus.index('gfx1036')
        rc, out = sh(f"./raw_hip_igpu {ordinal} 256", timeout=90)
        res['raw_hip'] = {'ordinal': ordinal, 'rc': rc, 'out': out[-600:]}
        beat(f"raw-HIP ordinal {ordinal}: rc={rc} {out[-200:]}")
        health('post_raw_hip')
    else:
        res['raw_hip'] = 'gfx1036 not found in rocminfo GPU order'

with open(os.path.join(OUT, 's3_c7.json'), 'w') as f:
    json.dump(res, f, indent=1, default=str)
print("LANDED:", res.get('vulkan_lane_landed'), flush=True)
beat("s3 c7 complete")
