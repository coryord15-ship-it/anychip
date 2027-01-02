#!/usr/bin/env python3
"""Bring Q-tip back (champion config) now that the manager
run is finished - Cory's go at 10:13. Verify it answers."""
import subprocess, time, os

WORK = "~/joe-link/gap-probe"
SRC = "~/src/llama.cpp"
SERVER_MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"

def run(cmd, timeout=60):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

srv = os.path.join(SRC, "build-hip-rpc-dual/bin/llama-server")
launch = (f"HIP_VISIBLE_DEVICES=0 setsid nohup {srv} -m {SERVER_MODEL} -ngl 99 "
          f"--n-cpu-moe 20 -c 131072 -ctk q8_0 -ctv q8_0 --flash-attn on "
          f"--host 0.0.0.0 --port 8080 > {WORK}/qtip-server.log 2>&1 &")
run(launch, 30)
for i in range(14):
    time.sleep(15)
    h = run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1]
    print(f"RESTORE_POLL {i}: {h}", flush=True)
    if '"ok"' in h:
        print("QTIP_UP: True", flush=True)
        break
print("DONE_RESTORE", flush=True)
