import os, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import subprocess, time
WORK = os.path.expanduser("~/battery-out/s3/c1work")
for (M, N, K) in [(2048, 2048, 128), (2048, 2048, 256), (2048, 1024, 1024),
                  (1024, 2048, 1024), (1536, 1536, 1536), (2048, 2048, 512)]:
    t0 = time.time()
    try:
        p = subprocess.run(f"./vk_lab gemm gemm_nn.spv {M} {N} {K} 1 1 - 0 0 0",
                           shell=True, capture_output=True, text=True, timeout=240, cwd=WORK)
        dt = time.time() - t0
        disp = [l for l in p.stdout.splitlines() if l.startswith("DISP")]
        print(f"{M}x{N}x{K}: rc={p.returncode} wall={dt:.1f}s {disp}", flush=True)
    except subprocess.TimeoutExpired:
        print(f"{M}x{N}x{K}: TIMEOUT", flush=True)
