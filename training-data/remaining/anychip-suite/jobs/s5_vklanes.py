#!/usr/bin/env python3
"""Battery session 5 — directed legs #1701 + #1791 (Vulkan lanes).
#1701: cooperative-matrix FP8 configs on the 9070's RADV +
whether the llama.cpp Vulkan backend runs an FP8 GGUF (needs the
session-5 FP8 GGUF + Vulkan build; if absent, that sub-leg is
recorded as pending-vehicle, NOT as a result).
#1791: C1 emulated GEMM, FP8-stored weights vs FP16-stored
weights, 1024^3 (under the ~2 s dispatch cap): bytes + speed.
Embeds vk_lab.c (base64) like session 3."""
import base64, json, os, subprocess, time
OUT = os.path.expanduser("~/battery-out")
C1 = os.path.expanduser("~/fp8-2000-run-zb/c1_vulkan")
res = {"boundary": {"device": "RX 9070 XT gfx1201 via RADV (Vulkan 1.4)",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
def run(cmd, env=None, timeout=300, cwd=None):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, env=e, cwd=cwd)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"

VK_LAB_B64 = "TRAINING_PAYLOAD payloads/da1f291b23711139.b64.txt"
os.makedirs("/tmp/vklab5", exist_ok=True)
with open("/tmp/vklab5/vk_lab.c", "wb") as f:
    f.write(base64.b64decode(VK_LAB_B64))
rc, out = run("gcc -O2 -o /tmp/vklab5/vk_lab /tmp/vklab5/vk_lab.c -lvulkan -lm 2>&1 | head -5; echo rc=$?")
res['vk_lab_build'] = out[-200:]
beat(f"vk_lab build: {out.strip()[-100:]}")

# ---- #1701 part 1: cooperative matrix FP8 configs ----
rc, out = run("/tmp/vklab5/vk_lab coopmat", env={"DEVNAME": "9070"}, timeout=120)
res['coopmat_9070'] = out[-3000:]
beat("coopmat query done")
rc, out = run("/tmp/vklab5/vk_lab coopmat", env={"DEVNAME": "5700"}, timeout=120)
res['coopmat_5700'] = out[-1500:]
beat("coopmat query (5700) done")

# ---- #1791: storage-only FP8 payoff on the emulated lane ----
for mode, key in (("gemm-fp8w", "1791_fp8stored"), ("gemm-fp16w", "1791_fp16stored")):
    rc, out = run(f"/tmp/vklab5/vk_lab {mode} 1024 1024 1024 0",
                  env={"DEVNAME": "9070"}, timeout=300)
    res[key] = {'rc': rc, 'out': out[-600:]}
    beat(f"#1791 {mode}: rc={rc} {out.strip()[-160:]}")

# ---- #1701 part 2: llama.cpp Vulkan backend + FP8 GGUF ----
gguf = os.path.join(OUT, "s5", "fp8_test.gguf")
vkcli = os.path.expanduser("~/wave4-llama/src/build-vulkan/bin/llama-cli")
if os.path.exists(gguf) and os.path.exists(vkcli):
    rc, out = run(f"{vkcli} -m {gguf} -p 'The capital of France is' -n 16 "
                  f"--temp 0 -ngl 99 --no-warmup 2>&1 | tail -20", timeout=420)
    res['1701_llama_vulkan_fp8'] = {'rc': rc, 'out': out[-1500:]}
    beat(f"#1701 llama-vulkan fp8: rc={rc}")
else:
    res['1701_llama_vulkan_fp8'] = {
        'pending': f"vehicle not built yet (gguf={os.path.exists(gguf)}, "
                   f"vkcli={os.path.exists(vkcli)}) — runs in the "
                   f"llama.cpp-cluster job, not a result here"}
    beat("#1701 llama part pending vehicle (recorded as pending)")

with open(os.path.join(OUT, 's5_vklanes.json'), 'w') as f:
    json.dump(res, f, indent=1)
beat("vklanes complete")
