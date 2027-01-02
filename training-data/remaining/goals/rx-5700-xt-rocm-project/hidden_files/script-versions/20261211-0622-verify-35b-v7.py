#!/usr/bin/env python3
"""Verify the 35B tok/s, v7 — the mix, with the device flag in
its correct syntax. The bench's own help says:
  -dev, --device <dev0/dev1/...>   (SLASH-separated)
v6 passed commas, which silently fell back to the main device.
This run: -dev Vulkan0/Vulkan1, -sm layer, -ts 3,2, -ngl 20
(12 layers 9070 / 8 layers 5700 / 20 in system RAM), with a
mid-load VRAM sample of both cards in the record.
"""
import subprocess, os, time

WORK = "~/joe-link/gap-probe"
BENCH = "~/src/llama.cpp/build-vulkan/bin/llama-bench"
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

print(run("pkill -f llama-bench; sleep 4; rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[|Used' | head -6", 90), flush=True)
print("devices:", run(f"{BENCH} --list-devices 2>&1 | head -6", 60), flush=True)

tag = "v35g-mix"
log = os.path.join(WORK, tag + ".log")
run(f"rm -f {log} {log}.done; nohup sh -c 'timeout 2400 {BENCH} -m \"{MODEL}\" -dev Vulkan0/Vulkan1 -ngl 20 -sm layer -ts 3,2 -p 512 -n 128 > {log} 2>&1; touch {log}.done' > /dev/null 2>&1 & echo bg", 60)
deadline = time.time() + 2500
sampled = False
while time.time() < deadline and not os.path.exists(log + ".done"):
    time.sleep(45)
    print("HEARTBEAT", tag, run(f"tail -1 {log} 2>/dev/null | cut -c1-90", 60).strip(), flush=True)
    if not sampled:
        print("MIDLOAD_VRAM", run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[|Used' | head -6; free -g | head -2", 60), flush=True)
        sampled = True
print(run(f"grep -iE 'Radeon|pp512|tg128|error|out of memory|failed' {log} | head -8", 60), flush=True)
print("DONE_VERIFY_35B_V7", flush=True)
