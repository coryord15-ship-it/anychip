#!/usr/bin/env python3
"""Isolated per-cell attempt runner (full-grid run, Jan 2, 2027).

Usage: isolated_attempt.py <device-name-substring> <proc-label>
Each (dtype, size) cell runs in its OWN subprocess, so a segfault in one cell
is recorded as that cell's WONT outcome (rc + last output line) instead of
killing the lane. Born from lanes G2/I: stock torch segfaulted the whole
process on first use of the iGPU and the RX 5700 XT (rc=139, core dumped).
Outcomes: RUNS (graded, TFLOP/s printed) / WONT (error or crash text recorded).
"""
import subprocess
import sys

CHILD = r"""
import time, torch, sys
needle, dtname, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
dt = getattr(torch, dtname)
target = None
for i in range(torch.cuda.device_count()):
    if needle in torch.cuda.get_device_name(i):
        target = i
dev = f"cuda:{target}"
if dtname in ("int8", "uint8", "int16", "int32", "int64"):
    lo = 0 if dtname == "uint8" else -8
    a = torch.randint(lo, 8, (n, n), device=dev, dtype=dt)
    b = torch.randint(lo, 8, (n, n), device=dev, dtype=dt)
else:
    a = torch.randn(n, n, device=dev, dtype=dt)
    b = torch.randn(n, n, device=dev, dtype=dt)
c = a @ b
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(5):
    c = a @ b
torch.cuda.synchronize()
secs = (time.perf_counter() - t0) / 5
print(f"TF {2.0 * n**3 / secs / 1e12:.3f}")
"""

def main():
    needle, label = sys.argv[1], sys.argv[2]
    cells = 0
    for dtname in ("float32", "float16", "bfloat16", "int8"):
        n = 1024
        p = subprocess.run([sys.executable, "-c", CHILD, needle, dtname, str(n)],
                           capture_output=True, text=True, timeout=300)
        out = (p.stdout or "") + (p.stderr or "")
        tf = None
        for line in out.splitlines():
            if line.startswith("TF "):
                tf = line.split()[1]
        if p.returncode == 0 and tf:
            print(f"RUNS {label} {dtname} {n}^3: {tf} TFLOP/s", flush=True)
            cells += 1
        else:
            tail = [l for l in out.strip().splitlines() if l.strip()]
            why = tail[-1][:300] if tail else f"rc={p.returncode} no output"
            print(f"WONT {label} {dtname} {n}^3: rc={p.returncode} {why}", flush=True)
    print(f"CELLS {cells}")

if __name__ == "__main__":
    main()
