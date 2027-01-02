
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
