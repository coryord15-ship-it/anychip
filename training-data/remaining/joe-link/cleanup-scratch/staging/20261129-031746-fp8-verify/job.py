# fp8-verify.py -- follow-up to fp8-int8-aotriton: pin down _scaled_mm
# transpose semantics with the corrected reference, _int_mm exactness
# against a CPU int32 reference, and the AOTriton image inventory.
# Same launcher pattern: gate, then payload under the ROCm venv Python.
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VENV = r"D:\YourProject\gpu-driver-research\windows\venv-rocm10\Scripts\python.exe"
HERE = os.path.dirname(os.path.abspath(__file__))
PAYLOAD_PATH = os.path.join(HERE, "fp8_verify_payload.py")


def log(*a):
    print(*a, flush=True)


def ps(cmd, timeout=120):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout


def gpu_mem():
    out = ps("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage')"
             ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
             "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage')"
             ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
             "Write-Output ([math]::Round($d.Sum/1MB,1));"
             "Write-Output ([math]::Round($s.Sum/1MB,1))")
    lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
    return float(lines[0]), float(lines[1])


def free_ram_gb():
    out = ps("$o=Get-CimInstance Win32_OperatingSystem;"
             "Write-Output ([math]::Round($o.FreePhysicalMemory/1MB,2))")
    return float(out.strip().splitlines()[-1])


def llama_procs():
    out = subprocess.run(["tasklist"], capture_output=True, text=True,
                         timeout=60).stdout.lower()
    return [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in out]


def gate(tag):
    try:
        ram = free_ram_gb()
        ded, shr = gpu_mem()
        procs = llama_procs()
    except Exception as e:
        log(f"GATE {tag}: ERROR {e}")
        return False
    ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs
    log(f"GATE {tag}: {'PASS' if ok else 'FAIL'} "
        f"ram_free_gb={ram} ded_mb={ded} shr_mb={shr} llama_procs={procs}")
    return ok


def wait_gate(tag, max_s=600):
    t0 = time.time()
    while True:
        if gate(tag):
            return True
        if time.time() - t0 > max_s:
            log(f"GATE {tag}: gave up after {max_s}s")
            return False
        time.sleep(30)


PAYLOAD = r'''
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def log(*a):
    print(*a, flush=True)


def err_str(ex):
    s = f"{type(ex).__name__}: {ex}"
    return s if len(s) <= 600 else s[:600] + " ...[truncated]"


import torch

dev = torch.device("cuda", 0)
log("torch:", torch.__version__, "| device:", torch.cuda.get_device_name(0))
torch.manual_seed(1234)

log()
log("=== _scaled_mm semantics: out vs A@B^T (documented) and A@B ===")
for dt_name in ("float8_e4m3fn", "float8_e5m2"):
    dt = getattr(torch, dt_name)
    n = 2048
    a16 = torch.randn(n, n, device=dev, dtype=torch.float16)
    b16 = torch.randn(n, n, device=dev, dtype=torch.float16)
    a8 = a16.to(dt)
    b8 = b16.to(dt)
    sa = torch.tensor(1.0, device=dev, dtype=torch.float32)
    sb = torch.tensor(1.0, device=dev, dtype=torch.float32)
    try:
        c = torch._scaled_mm(a8, b8.t(), scale_a=sa, scale_b=sb,
                             out_dtype=torch.float16)
        torch.cuda.synchronize()
        ref_t = a8.float() @ b8.float().t()
        ref_n = a8.float() @ b8.float()
        rel_t = ((c.float() - ref_t).norm() / ref_t.norm()).item()
        rel_n = ((c.float() - ref_n).norm() / ref_n.norm()).item()
        log(f"{dt_name}: rel err vs A@B^T = {rel_t:.5f} | "
            f"vs A@B = {rel_n:.5f}")
    except Exception as ex:
        log(f"{dt_name}: ERROR {err_str(ex)}")
    del a16, b16, a8, b8
    torch.cuda.empty_cache()

log()
log("=== _int_mm exactness vs CPU int32 reference (N=1024) ===")
n = 1024
a = torch.randint(-8, 9, (n, n), device=dev, dtype=torch.int8)
w = torch.randint(-8, 9, (n, n), device=dev, dtype=torch.int8)
try:
    c = torch._int_mm(a, w.t())
    torch.cuda.synchronize()
    ref = a.cpu().int() @ w.cpu().t().contiguous().int()
    cd = c.cpu()
    log("equal:", torch.equal(cd, ref),
        "| max_abs_diff:", (cd - ref).abs().max().item())
except Exception as ex:
    log(f"_int_mm exactness: ERROR {err_str(ex)}")

log()
log("=== AOTriton image inventory ===")
tdir = os.path.dirname(torch.__file__)
img = os.path.join(tdir, "lib", "aotriton.images", "amd-gfx120x")
for root, dirs, files in os.walk(img):
    rel = os.path.relpath(root, img)
    log("dir:", rel, "| n_files:", len(files))
    for f in sorted(files)[:25]:
        log("   ", f, os.path.getsize(os.path.join(root, f)))
sig = os.path.join(img, "__signature__")
if os.path.isfile(sig):
    try:
        with open(sig, "r", errors="replace") as fh:
            log("__signature__ content:", fh.read()[:500])
    except Exception as ex:
        log("__signature__ read ERROR:", err_str(ex))
log("DONE")
'''


def main():
    log("fp8-verify launcher: gate first (clean machine rule)")
    if not wait_gate("pre"):
        log("RESULT: gate never passed; nothing ran")
        return 1
    if not os.path.isfile(VENV):
        log("RESULT: venv python missing at", VENV)
        return 1
    with open(PAYLOAD_PATH, "w", encoding="utf-8") as f:
        f.write(PAYLOAD)
    r = subprocess.run([VENV, "-u", PAYLOAD_PATH], cwd=HERE)
    log("payload exit code:", r.returncode)
    gate("post")
    return 0 if r.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
