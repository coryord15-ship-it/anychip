#!/usr/bin/env python3
"""Verify the 35B's tok/s on the 9070 XT, take 2: shards read from
the Windows NVMe mount (LM Studio store originals), NOT the
Linux-side copies on the USB SanDisk. Same bench: gfx1201 HIP
llama-bench, HIP_VISIBLE_DEVICES=0 (RX 9070 XT), max-fit offload.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"
BENCH = "~/src/llama.cpp/build-hip1201/bin/llama-bench"

def run(cmd, timeout=300, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

model = run("find ~/.lmstudio/models -iname '*35B-A3B*00001*.gguf' 2>/dev/null | head -1", 240).strip()
print("MODEL:", model, flush=True)
print(run("df -h /mnt/win-c | tail -1; free -g | head -2", 60), flush=True)
if model:
    for ngl in (18, 14, 10):
        out = run(f"timeout 1500 {BENCH} -m '{model}' -ngl {ngl} -p 512 -n 128 2>&1 | "
                  "grep -iE 'device 0|pp512|tg128|error|out of memory|failed' | head -6", 1600,
                  extra_env={"HIP_VISIBLE_DEVICES": "0"})
        print(f"NGL{ngl}", out, flush=True)
        if "tg128" in out:
            break
print("DONE_VERIFY_35B_NVME", flush=True)
