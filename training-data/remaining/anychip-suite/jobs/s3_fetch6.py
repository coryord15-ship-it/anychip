import os, sys
_VENV = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(_VENV):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)] + sys.argv[1:])
import subprocess, time
WORK = os.path.expanduser("~/battery-out/s3/c1work")
for (M, N, K, W) in [(1024, 1024, 2048, 1), (1024, 1024, 4096, 1),
                     (1024, 1024, 8192, 0), (2048, 2048, 128, 0),
                     (1280, 1280, 1024, 1)]:
    t0 = time.time()
    try:
        p = subprocess.run(f"./vk_lab gemm gemm_nn.spv {M} {N} {K} 1 {W} - 0 0 0",
                           shell=True, capture_output=True, text=True, timeout=240, cwd=WORK)
        dt = time.time() - t0
        disp = [l for l in p.stdout.splitlines() if l.startswith("DISP")]
        lost = "DEVICE_LOST" if "VKFAIL -4" in (p.stdout + p.stderr) else ""
        print(f"{M}x{N}x{K} w{W}: rc={p.returncode} wall={dt:.1f}s {disp} {lost}", flush=True)
    except subprocess.TimeoutExpired:
        print(f"{M}x{N}x{K} w{W}: TIMEOUT", flush=True)
