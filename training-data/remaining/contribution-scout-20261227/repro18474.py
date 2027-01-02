# Repro for ROCm/rocm-libraries #18474 (gfx1201 hipBLASLt BF16
# MT128x128x32 DTVB1: wrong results ~1/400 + GPU hang under copy traffic).
# Protocol re-implemented from the issue text (reporter's scripts not run):
#   GEMM: torch.mm(x[100,5120], W[4096,5120].T, out=y[:, :4096]) in bf16.
#   check mode: repeat N times, compare every result bit-for-bit vs first.
#   hang mode: tight loop + a thread copying 4 MiB pageable host->GPU / 20 ms.
# Usage: repro18474.py --mode probe|check|hang [--n 20000] [--seconds 600]
import argparse, json, os, sys, threading, time

ap = argparse.ArgumentParser()
ap.add_argument("--mode", required=True)
ap.add_argument("--n", type=int, default=20000)
ap.add_argument("--seconds", type=int, default=600)
args = ap.parse_args()

import torch

def emit(kind, **kw):
    print(json.dumps({"kind": kind, **kw}), flush=True)

# pick the gfx1201 (9070 XT) by name, never by assumed index
devs = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
idx = next((i for i, n in enumerate(devs) if "9070" in n or "1201" in n), None)
if idx is None:
    emit("fatal", error="no gfx1201 device by name", devices=devs); sys.exit(2)
dev = torch.device("cuda", idx)
free, total = torch.cuda.mem_get_info(dev)
emit("device", name=devs[idx], index=idx, vram_free_mib=free // 2**20,
     vram_total_mib=total // 2**20, torch=torch.__version__, hip=torch.version.hip,
     guard=os.environ.get("TENSILE_AUTO_GSU_ALGO"))

torch.manual_seed(20261227)
x = torch.randn(100, 5120, dtype=torch.bfloat16, device=dev)
W = torch.randn(4096, 5120, dtype=torch.bfloat16, device=dev)
y = torch.empty(100, 8192, dtype=torch.bfloat16, device=dev)
out = y[:, :4096]

def gemm():
    return torch.mm(x, W.t(), out=out)

if args.mode == "probe":
    for _ in range(10):
        gemm()
    torch.cuda.synchronize(dev)
    emit("probe_done")
    sys.exit(0)

# reference: first result; sanity anchor: fp32 GEMM on CPU (independent of
# the GPU fp32 path -- on the rocm10.2 Windows build the on-device fp32 mm
# died with hipErrorOutOfMemory despite 16 GB free; CPU anchor avoids that
# path entirely and never blocks the protocol if it fails)
ref = gemm().clone()
torch.cuda.synchronize(dev)
try:
    ref32 = (x.float().cpu() @ W.float().cpu().t())
    anchor_maxdiff = (ref.float().cpu() - ref32).abs().max().item()
except Exception as e:
    anchor_maxdiff = None
    emit("anchor_failed", error=f"{type(e).__name__}: {e}")
emit("reference", anchor_fp32_maxdiff=anchor_maxdiff)

# Compare path: torch.equal is broken on this stack (torch 2.15.0+rocm10.2.0
# Windows nightly) -- it raises hipErrorOutOfMemory on the first call with
# ~16 GB free (verified by a dedicated diagnostic: GEMM-only loop runs flat
# for 3000 iters, equal arm dies at iteration 0). Compare bit-for-bit on CPU
# instead: same sync-per-iteration structure as the reporter's loop (equal
# returns a host bool, so his loop syncs every iteration too).
ref_cpu_i16 = ref.view(torch.int16).cpu()

def diff_count(r):
    d = (r.view(torch.int16).cpu() != ref_cpu_i16)
    return int(d.sum().item())

if args.mode == "check":
    wrong = 0
    first_bad = None
    t0 = time.time()
    for i in range(args.n):
        r = gemm()
        nbad = diff_count(r)
        if nbad:
            wrong += 1
            if first_bad is None:
                first_bad = {"iter": i, "bad_elems": nbad,
                             "total_elems": int(ref.numel())}
                emit("first_bad", **first_bad)
        if (i + 1) % 5000 == 0:
            emit("check_progress", done=i + 1, wrong=wrong,
                 elapsed_s=round(time.time() - t0, 1))
    torch.cuda.synchronize(dev)
    emit("check_done", n=args.n, wrong=wrong, elapsed_s=round(time.time() - t0, 1),
         first_bad=first_bad)
    sys.exit(0)

if args.mode == "hang":
    stop = threading.Event()
    def copier():
        host = torch.empty(4 * 2**20 // 2, dtype=torch.int16)  # 4 MiB pageable
        while not stop.is_set():
            _ = host.to(dev, non_blocking=False)
            time.sleep(0.02)
    th = threading.Thread(target=copier, daemon=True)
    th.start()
    t0 = time.time()
    iters = 0
    wrong = 0
    while time.time() - t0 < args.seconds:
        r = gemm()
        iters += 1
        if iters % 500 == 0:
            torch.cuda.synchronize(dev)
            if diff_count(r):
                wrong += 1
            emit("hang_progress", iters=iters, wrong_checks=wrong,
                 elapsed_s=round(time.time() - t0, 1))
    stop.set()
    torch.cuda.synchronize(dev)
    emit("hang_done", iters=iters, wrong_checks=wrong,
         elapsed_s=round(time.time() - t0, 1), completed=True)
    sys.exit(0)
