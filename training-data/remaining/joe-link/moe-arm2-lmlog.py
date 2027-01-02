# moe-arm2-lmlog.py -- pull Arm 1's exact GPU footprint from
# LM Studio's server log (the 30B loads at ratio 0.7 / 0.5 /
# 0.85 on Nov 28): offloaded-layer counts and per-device
# model buffer sizes. ASCII only.
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

LOGDIR = r"~\.lmstudio\server-logs\2026-11"
KEYS = ("offloaded", "model buffer", "buffer size", "ROCm0",
        "n_gpu_layers", "offload", "VRAM", "assign")
files = []
if os.path.isdir(LOGDIR):
    files = [os.path.join(LOGDIR, f) for f in os.listdir(LOGDIR)
             if f.endswith(".log")]
print("log files:", files, flush=True)

for path in files:
    print(f"\n===== {path} =====", flush=True)
    try:
        with open(path, "r", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as e:
        print("read failed:", e, flush=True)
        continue
    hits = 0
    for i, line in enumerate(lines):
        low = line.lower()
        if "qwen3-coder" in low and ("load" in low or "jit" in low):
            print(f"[{i}] {line[:220]}", flush=True)
            hits += 1
        elif any(k.lower() in low for k in KEYS) and (
                "30b" in low or "coder" in low or "buffer" in low
                or "offload" in low):
            print(f"[{i}] {line[:220]}", flush=True)
            hits += 1
        if hits > 120:
            print("... (hit cap)", flush=True)
            break
print("\nLMLOG DONE", flush=True)
