import subprocess, os, glob, json

def sh(cmd, timeout=300, env=None):
    e = dict(os.environ); e["PATH"] = "/opt/rocm/bin:/usr/local/bin:/usr/bin:/bin:" + e.get("PATH", "")
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e)
        return r.returncode, (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("FRAMEWORK GATES START (Q-tip down, session)", flush=True)
PROBE = r'''
import sys, json
out = {"device_arg": sys.argv[1] if len(sys.argv) > 1 else "0"}
try:
    import torch
    out["torch"] = torch.__version__
    out["hip"] = getattr(torch.version, "hip", None)
    if not torch.cuda.is_available():
        out["error"] = "cuda/hip not available"
        print(json.dumps(out)); sys.exit(0)
    d = torch.device("cuda:0")
    name = torch.cuda.get_device_name(0)
    out["device_name"] = name
    res = {}
    for dn, dt in [("fp16", torch.float16), ("bf16", torch.bfloat16), ("fp32", torch.float32)]:
        try:
            a = torch.randn(512, 512, device=d, dtype=dt)
            b = torch.randn(512, 512, device=d, dtype=dt)
            c = a @ b
            ref = (a.float().cpu() @ b.float().cpu())
            err = (c.float().cpu() - ref).abs().max().item()
            import time
            x = torch.randn(2048, 2048, device=d, dtype=dt); y = torch.randn(2048, 2048, device=d, dtype=dt)
            for _ in range(3): _ = x @ y
            torch.cuda.synchronize(); t0 = time.time()
            reps = 10
            for _ in range(reps): _ = x @ y
            torch.cuda.synchronize(); el = time.time() - t0
            tf = 2 * 2048**3 / (el / reps) / 1e12
            res[dn] = {"maxerr": round(err, 4), "tf2048": round(tf, 1)}
        except Exception as ex:
            res[dn] = {"error": str(ex)[:160]}
    out["matmul"] = res
    try:
        import triton
        out["triton"] = triton.__version__
    except Exception as ex:
        out["triton"] = None
except Exception as ex:
    out["error"] = f"torch import: {str(ex)[:160]}"
print(json.dumps(out))
'''
D = "/home/user/framework-gates"; os.makedirs(D, exist_ok=True)
with open(os.path.join(D, "torch_probe.py"), "w") as f: f.write(PROBE)

cands = ["/usr/bin/python3", "/home/user/gpu-venv/bin/python"]
for pat in ["/home/user/*venv*/bin/python", "/home/user/venv*/bin/python", "/home/user/src/*/venv/bin/python"]:
    cands += sorted(glob.glob(pat))
cands = [c for c in dict.fromkeys(cands) if os.path.exists(c)]
print("python candidates:", cands, flush=True)
envs_with_torch = []
for py in cands:
    rc, out = sh(f"{py} -c \"import torch; print(torch.__version__)\"", timeout=120)
    v = out.strip().splitlines()[-1] if out.strip() else ""
    print(f"ENV {py}: {'torch ' + v if rc == 0 else 'no torch'}", flush=True)
    if rc == 0: envs_with_torch.append(py)

if not envs_with_torch:
    print("FRAMEWORK VERDICT: UNKNOWN - no python env with torch found on this box", flush=True)
else:
    py = envs_with_torch[0]
    print(f"probing with {py}", flush=True)
    # device 0 = 9070 XT, device 1 = 5700 XT (no override, ever), device 2 = iGPU (override, isolated child)
    for label, vis, extra in [("gfx1201-9070XT", "0", {}), ("gfx1010-5700XT", "1", {}),
                              ("gfx1036-iGPU", "2", {"HSA_OVERRIDE_GFX_VERSION": "10.3.0"})]:
        env = {"HIP_VISIBLE_DEVICES": vis}; env.update(extra)
        rc, out = sh(f"{py} {D}/torch_probe.py 0", timeout=600, env=env)
        line = [l for l in out.splitlines() if l.startswith("{")]
        print(f"GATE {label}: {line[-1][:500] if line else out[-300:]}", flush=True)
print("FRAMEWORK GATES END (Q-tip left DOWN, session rule)", flush=True)
