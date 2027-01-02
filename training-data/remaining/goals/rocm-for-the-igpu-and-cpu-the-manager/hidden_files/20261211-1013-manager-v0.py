#!/usr/bin/env python3
"""Build and run Manager v0 on the box: hipcc compile for
gfx1030, run under the override against the iGPU, print the
full output. The box was emptied on Cory's order - nothing
to unload, and Q-tip is NOT relaunched (his kill stands)."""
import subprocess, os, base64

WORK = "~/joe-link/gap-probe"
os.makedirs(WORK, exist_ok=True)
CPP_B64 = "TRAINING_PAYLOAD payloads/9037f7bf6c140345.b64.txt"

def run(cmd, timeout=300, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

print("BASELINE: " + run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[[0-9]\\].*Used' | tr '\\n' ' '", 30)[1][:220], flush=True)
src = os.path.join(WORK, "manager_v0.cpp")
open(src, "wb").write(base64.b64decode(CPP_B64))
binp = os.path.join(WORK, "manager_v0")
rc, out = run(f"/opt/rocm/bin/hipcc --offload-arch=gfx1030 -O3 {src} -lrocblas -o {binp} 2>&1 | tail -5; ls -la {binp}", 600)
print(f"BUILD rc={rc}: " + out.replace("\n", " | ")[:300], flush=True)
if rc == 0:
    rc, out = run(f"timeout 900 {binp}", 960,
                  {"HIP_VISIBLE_DEVICES": "2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})
    print(f"RUN rc={rc}:\n" + out[:2400], flush=True)
print("DONE_MANAGER_V0", flush=True)
