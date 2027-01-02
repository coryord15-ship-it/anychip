#!/usr/bin/env python3
"""Cory's request: verify the 35B's tok/s on the Linux box, on the
9070 XT. Max-fit offload on the 9070 (16 GB card, 35.2 GB model —
the rest stays in system RAM via mmap; that split is stated in the
report). Uses the gfx1201 HIP llama-bench built tonight, device
pinned with HIP_VISIBLE_DEVICES=0 (proven = RX 9070 XT). Local
shard copies preferred over the Windows mount.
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

print(run("free -g | head -2; ls -la ~/q1*/ 2>/dev/null | head; "
          "find ~ -iname '*35B-A3B*00001*.gguf' 2>/dev/null | head -3", 240), flush=True)
model = run("find ~ -iname '*35B-A3B*00001*.gguf' 2>/dev/null | head -1").strip()
if not model:
    model = run("find ~/.lmstudio/models -iname '*35B-A3B*00001*.gguf' 2>/dev/null | head -1", 240).strip()
print("MODEL:", model, flush=True)
if model:
    for ngl in (18, 14, 10):
        out = run(f"timeout 1500 {BENCH} -m '{model}' -ngl {ngl} -p 512 -n 128 2>&1 | "
                  "grep -iE 'device 0|pp512|tg128|error|out of memory|failed' | head -6", 1600,
                  extra_env={"HIP_VISIBLE_DEVICES": "0"})
        print(f"NGL{ngl}", out, flush=True)
        if "tg128" in out:
            break
print("DONE_VERIFY_35B", flush=True)
