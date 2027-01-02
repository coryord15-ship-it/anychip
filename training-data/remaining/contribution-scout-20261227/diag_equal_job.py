# Diagnostic for the #18474 repro blocker: torch.equal dies with
# hipErrorOutOfMemory on torch 2.15.0+rocm10.2.0 / 9070 XT while GEMMs run
# fine. Two subprocess arms (fresh process each), same GEMM as the repro:
#   A: 3000 GEMMs, no compare, memory printed every 500
#   B: 3000 GEMMs, torch.equal every iteration, memory printed every 500
# Plus: dump how far run4's check_stock actually got (progress lines in the
# saved arm log).
import json, os, subprocess, sys

PY = r"D:\tools\fix193658-nightly-venv\Scripts\python.exe"
WORK = r"D:\tools\repro-18474"

def emit(kind, **kw):
    print(json.dumps({"kind": kind, **kw}), flush=True)

# how far did run4 get?
try:
    with open(os.path.join(WORK, "check_stock.log"), errors="replace") as f:
        lines = f.read().splitlines()
    prog = [ln for ln in lines if "check_progress" in ln or "first_bad" in ln]
    emit("run4_check_progress", lines=prog[:12], total_lines=len(lines))
except Exception as e:
    emit("run4_check_progress", error=str(e))

CHILD = r'''
import json, sys, torch
mode = sys.argv[1]
devs = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
idx = next(i for i, n in enumerate(devs) if "9070" in n)
dev = torch.device("cuda", idx)
torch.manual_seed(20261227)
x = torch.randn(100, 5120, dtype=torch.bfloat16, device=dev)
W = torch.randn(4096, 5120, dtype=torch.bfloat16, device=dev)
y = torch.empty(100, 8192, dtype=torch.bfloat16, device=dev)
out = y[:, :4096]
ref = torch.mm(x, W.t(), out=out).clone()
torch.cuda.synchronize(dev)
def mem():
    free, total = torch.cuda.mem_get_info(dev)
    return {"free_mib": free // 2**20, "alloc_mib": torch.cuda.memory_allocated(dev) // 2**20}
print(json.dumps({"kind": "start", "mode": mode, **mem()}), flush=True)
wrong = 0
for i in range(3000):
    r = torch.mm(x, W.t(), out=out)
    if mode == "equal":
        if not torch.equal(r, ref):
            wrong += 1
    if (i + 1) % 500 == 0:
        torch.cuda.synchronize(dev)
        print(json.dumps({"kind": "prog", "mode": mode, "done": i + 1, "wrong": wrong, **mem()}), flush=True)
torch.cuda.synchronize(dev)
print(json.dumps({"kind": "done", "mode": mode, "wrong": wrong, **mem()}), flush=True)
'''

for mode in ("gemm_only", "equal"):
    p = subprocess.run([PY, "-c", CHILD, mode], capture_output=True, text=True, timeout=600)
    emit("arm", mode=mode, rc=p.returncode,
         out=(p.stdout or "").strip().splitlines()[-8:],
         err=(p.stderr or "").strip().splitlines()[-4:])
print("PROGRESS label=diag-equal done=1 total=1 value=done", flush=True)
