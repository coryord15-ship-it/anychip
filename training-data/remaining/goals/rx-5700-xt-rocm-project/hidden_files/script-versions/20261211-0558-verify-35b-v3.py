#!/usr/bin/env python3
"""Verify the 35B tok/s on the 9070 XT, v3. First: find and kill
any orphaned llama-bench still holding VRAM from the watchdog-
killed v1 run, and confirm the card is back at baseline. Then
run the bench ladder (16 -> 14 -> 12) with heartbeats, NVMe
shards, HIP build, HIP_VISIBLE_DEVICES=0.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"
BENCH = "~/src/llama.cpp/build-hip1201/bin/llama-bench"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

def run(cmd, timeout=120, cwd=WORK, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

print("GPU procs before:", run("rocm-smi --showpids 2>/dev/null | head -12; ps aux | grep -i 'llama' | grep -v grep", 60), flush=True)
print(run("pkill -f llama-bench; sleep 5; echo killed", 60), flush=True)
print("GPU procs after:", run("rocm-smi --showpids 2>/dev/null | head -12; ps aux | grep -i 'llama' | grep -v grep; rocm-smi --showmeminfo vram 2>/dev/null | head -8", 60), flush=True)

for ngl in (16, 14, 12):
    tag = f"v35c-ngl{ngl}"
    log = os.path.join(WORK, tag + ".log")
    run(f"rm -f {log} {log}.done; HIP_VISIBLE_DEVICES=0 nohup sh -c 'timeout 2400 {BENCH} -m \"{MODEL}\" -ngl {ngl} -p 512 -n 128 > {log} 2>&1; touch {log}.done' > /dev/null 2>&1 & echo bg", 60)
    deadline = time.time() + 2500
    while time.time() < deadline and not os.path.exists(log + ".done"):
        time.sleep(45)
        print("HEARTBEAT", tag, run(f"tail -1 {log} 2>/dev/null | cut -c1-90", 60).strip(), flush=True)
    out = run(f"grep -iE 'device 0|pp512|tg128|error|out of memory|failed' {log} | head -6", 60)
    print(f"NGL{ngl}", out, flush=True)
    if "tg128" in out:
        break
print("DONE_VERIFY_35B_V3", flush=True)
