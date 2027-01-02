# Joe Link job body: issue2-stock-bench
# Verifies rx5700xt-rocm issue #2 on Cory's own 5700 XT:
#  - installs AMD's STOCK stable wheels (rocm 10.2.0, device-gfx1010 extra)
#    into an ISOLATED venv at D:\tools\issue2-stock-venv (nothing standing touched)
#  - inventories the installed rocblas library for gfx1010
#  - runs the visitor's exact bench: torch.matmul square, fp32/fp16/bf16,
#    n=1024/2048/4096, 3 warm-up + 20 timed
#  - if the Dec nightly venv still exists, runs the same bench under it too
import json, os, subprocess, sys, time

VENV = r"D:\tools\issue2-stock-venv"
INDEX = "https://stable.repo.amd.com/rocm/whl-next/"
LOG = r"D:\tools\issue2-install.log"

BENCH = r'''
import json, time, torch
devs = [(i, torch.cuda.get_device_name(i)) for i in range(torch.cuda.device_count())]
print("DEVICES", json.dumps(devs))
idx = None
for i, name in devs:
    if "5700" in name:
        idx = i
props = torch.cuda.get_device_properties(idx)
arch = getattr(props, "gcnArchName", "?")
print("TARGET", idx, torch.cuda.get_device_name(idx), arch)
assert "gfx1010" in arch, "arch assert failed: " + str(arch)
torch.cuda.set_device(idx)
free, total = torch.cuda.mem_get_info(idx)
print(f"VRAM free {free/2**30:.2f} / {total/2**30:.2f} GB")
print("TORCH", torch.__version__)
# correctness canary at n=1024 fp16 vs float64 CPU reference
a = torch.randn(1024, 1024, dtype=torch.float16, device="cuda")
b = torch.randn(1024, 1024, dtype=torch.float16, device="cuda")
c = (a @ b).float().cpu()
ref = a.double().cpu() @ b.double().cpu()
cos = torch.nn.functional.cosine_similarity(c.flatten(), ref.flatten().float(), dim=0).item()
print(f"CANARY fp16 n=1024 cosine_vs_f64cpu {cos:.7f}")
del a, b, c, ref
torch.cuda.empty_cache()
print("  size        fp32        fp16        bf16   fp16/fp32")
print("            TFLOPS      TFLOPS      TFLOPS")
res = {}
for n in (1024, 2048, 4096):
    row = {}
    for name, dt in (("fp32", torch.float32), ("fp16", torch.float16), ("bf16", torch.bfloat16)):
        try:
            x = torch.randn(n, n, dtype=dt, device="cuda")
            y = torch.randn(n, n, dtype=dt, device="cuda")
            for _ in range(3):
                _ = x @ y
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                _ = x @ y
            torch.cuda.synchronize()
            dt_s = time.perf_counter() - t0
            row[name] = 20 * 2 * n**3 / dt_s / 1e12
            del x, y
            torch.cuda.empty_cache()
        except Exception as e:
            row[name] = "ERR: " + str(e)[:160]
    res[n] = row
    def fmt(v):
        return f"{v:8.2f}   " if isinstance(v, float) else f"{str(v)[:11]:11}"
    ratio = ""
    if isinstance(row.get("fp16"), float) and isinstance(row.get("fp32"), float):
        ratio = f"{row['fp16']/row['fp32']:.2f}x"
    print(f"  {n:<6}   {fmt(row['fp32'])} {fmt(row['fp16'])} {fmt(row['bf16'])} {ratio}")
print("RESULT_JSON " + json.dumps(res))
'''


def run(cmd, timeout=1200, log=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    kw = dict(capture_output=True, text=True, timeout=timeout)
    r = subprocess.run(cmd, **kw)
    out = (r.stdout or "") + (r.stderr or "")
    if log:
        with open(log, "a", encoding="utf-8", errors="replace") as f:
            f.write(out + "\n")
    return r.returncode, out


def main():
    print("PROGRESS label=issue2-stock-bench done=0 total=5 value=env", flush=True)
    rc, out = run(["powercfg", "/getactivescheme"])
    print("POWER_SCHEME", out.strip().splitlines()[-1] if out.strip() else "?")
    rc, out = run(["powercfg", "/query", "SCHEME_CURRENT", "SUB_PCIEXPRESS", "ASPM"], timeout=60)
    asp = [l.strip() for l in out.splitlines() if "Current AC Power Setting" in l or "Aktuelle" in l]
    print("ASPM_AC", asp[0] if asp else "unread: " + out.strip()[:200])
    # wmic was removed from Windows 11 26H2 — informational only, never fatal.
    # (First firing 20261228-032148 died here with FileNotFoundError before
    # any real work; the bench name-asserts the card via torch regardless.)
    try:
        rc, out = run(["powershell", "-NoProfile", "-Command",
                       "Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + ' ' + $_.DriverVersion }"],
                      timeout=60)
        print("ADAPTERS", " | ".join(l.strip() for l in out.splitlines() if l.strip()))
    except Exception as e:
        print("ADAPTERS unavailable:", str(e)[:160])

    print("PROGRESS label=issue2-stock-bench done=1 total=5 value=venv", flush=True)
    if os.path.exists(LOG):
        os.remove(LOG)
    py = sys.executable
    print("AGENT_PYTHON", py)
    if not os.path.exists(os.path.join(VENV, "Scripts", "python.exe")):
        rc, out = run([py, "-m", "venv", VENV], timeout=600, log=LOG)
        print("VENV_CREATE rc", rc)
    vpy = os.path.join(VENV, "Scripts", "python.exe")

    print("PROGRESS label=issue2-stock-bench done=2 total=5 value=install", flush=True)
    rc, out = run([vpy, "-m", "pip", "install", "--upgrade", "pip", "-q"], timeout=900, log=LOG)
    specs = ["rocm[device-gfx1010]==10.2.0", "torch==2.15.0+rocm10.2.0", "numpy"]
    rc, out = run([vpy, "-m", "pip", "install", "-q", "--index-url", INDEX] + specs,
                  timeout=4200, log=LOG)
    if rc != 0:
        print("INSTALL primary failed rc", rc, "- retrying with PyPI as extra index")
        rc, out = run([vpy, "-m", "pip", "install", "-q", "--index-url", INDEX,
                       "--extra-index-url", "https://pypi.org/simple"] + specs,
                      timeout=4200, log=LOG)
    print("INSTALL rc", rc)
    if rc != 0:
        print("RESULT_JSON " + json.dumps({"fatal": "pip install failed", "log": LOG}))
        return

    print("PROGRESS label=issue2-stock-bench done=3 total=5 value=inventory", flush=True)
    inv = (
        "import glob, json, os, site\n"
        "cands = []\n"
        "for sp in site.getsitepackages():\n"
        "    cands += glob.glob(os.path.join(sp, '_rocm_sdk_libraries', 'bin', 'rocblas', 'library', '*'))\n"
        "names = sorted(os.path.basename(c) for c in cands)\n"
        "print('LIB_COUNT', len(names))\n"
        "print('LIB_GFX1010', sum('gfx1010' in n for n in names))\n"
        "print('LIB_HH', json.dumps([n for n in names if 'Type_HH' in n or 'Type_HS' in n]))\n"
    )
    rc, out = run([vpy, "-c", inv], timeout=300)
    print(out.strip())

    bench_path = r"D:\tools\issue2-bench.py"
    with open(bench_path, "w", encoding="utf-8") as f:
        f.write(BENCH)

    print("PROGRESS label=issue2-stock-bench done=4 total=5 value=bench-stock", flush=True)
    rc, out = run([vpy, bench_path], timeout=2400)
    print("=== STOCK 10.2.0 VENV BENCH rc", rc, "===")
    print(out.strip()[-6000:])

    nightly_py = r"D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\Scripts\python.exe"
    if os.path.exists(nightly_py):
        print("PROGRESS label=issue2-stock-bench done=5 total=5 value=bench-nightly", flush=True)
        rc, out = run([nightly_py, "-c",
                       "import torch, site, glob, os\n"
                       "print('NIGHTLY_TORCH', torch.__version__)\n"
                       "c = []\n"
                       "for sp in site.getsitepackages():\n"
                       "    c += glob.glob(os.path.join(sp, '_rocm_sdk_libraries', 'bin', 'rocblas', 'library', '*'))\n"
                       "    c += glob.glob(os.path.join(sp, 'torch', 'lib', 'rocblas', 'library', '*'))\n"
                       "print('NIGHTLY_LIB_COUNT', len(c))\n"], timeout=300)
        print(out.strip())
        rc, out = run([nightly_py, bench_path], timeout=2400)
        print("=== NIGHTLY VENV BENCH rc", rc, "===")
        print(out.strip()[-6000:])
    else:
        print("NIGHTLY_VENV not present at", nightly_py)

    rc, out = run(["powercfg", "/getactivescheme"])
    print("POWER_SCHEME_END", out.strip().splitlines()[-1] if out.strip() else "?")
    print("=== ISSUE2 STOCK BENCH DONE (status=done) ===")


main()
