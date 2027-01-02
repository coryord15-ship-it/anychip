# gdr-read.py -- print the key files for the combined cache +
# kernel-pick retest: existing ROCm 10.3 results, the ctypes
# rocBLAS bench (what it measures), and the selection override.
import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
W = r"D:\YourProject\gpu-driver-research\windows"
G = r"D:\YourProject\gpu-driver-research\bench\gemm"

FILES = [
    os.path.join(W, "results", "rocblas-rocm10.3.txt"),
    os.path.join(W, "results", "torch-gemm-rocm10.3.txt"),
    os.path.join(W, "results",
                 "rocblas-ctypes-gemm-20261123-174131.json"),
    os.path.join(G, "gfx1201_fp16_nn_selection_override.csv"),
    os.path.join(W, "bench_rocblas_ctypes.py"),
]

for p in FILES:
    print(f"\n===== {p} =====", flush=True)
    try:
        with open(p, "r", errors="replace") as f:
            data = f.read()
        print(data[:9000], flush=True)
        if len(data) > 9000:
            print(f"... [{len(data)} bytes total]", flush=True)
    except OSError as e:
        print(f"<{e}>", flush=True)
print("\nREAD DONE", flush=True)
