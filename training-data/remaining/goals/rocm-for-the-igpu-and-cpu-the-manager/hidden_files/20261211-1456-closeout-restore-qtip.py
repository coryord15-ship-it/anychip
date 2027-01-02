import subprocess, os, time, sys
def run(cmd, timeout=120):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LLAMA = "~/src/llama.cpp"
SRV = f"{LLAMA}/build-hip-rpc-dual/bin/llama-server"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOGF = "~/joe-link/gap-probe/qtip-server.log"
for pat in ["llama-server", "ggml-rpc-server", "llama-bench", "llama-cli"]:
    run(f"pkill -f '[{pat[0]}]{pat[1:]}'")
deadline = time.time() + 90; clean = False
while time.time() < deadline:
    _, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'Used Memory'")
    nums = []
    for line in v.split("\n"):
        try: nums.append(int(line.rsplit(":", 1)[1].strip()) // 1048576)
        except Exception: pass
    _, ps = run("pgrep -a -f '[l]lama|[g]gml-rpc' | head -2")
    if len(nums) >= 3 and nums[0] < 1000 and nums[2] < 300 and not ps:
        clean = True; break
    time.sleep(3)
print(("CLEAN_PASS" if clean else "CLEAN_FAIL"), flush=True)
if not clean: sys.exit(0)
cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m '{MODEL}' "
       f"-ngl 99 --n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 0.0.0.0 --port 8080 > {LOGF} 2>&1 < /dev/null & echo PID=$!")
rc, out = run(cmd, timeout=90)
print("QTIP_LAUNCH: " + out[-160:], flush=True)
for t in range(0, 601, 30):
    time.sleep(30)
    rc, h = run("curl -s --max-time 5 http://127.0.0.1:8080/health")
    _, ps = run("pgrep -a -f '[l]lama-server' | head -2")
    if "ok" in h:
        _, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\\[[0-9]\\].*Used' | head -4")
        print(f"QTIP_HEALTHY at ~{t+30}s VRAM: " + " / ".join(l.split(":")[-1].strip() for l in v.split("\n") if l), flush=True)
        break
    if not ps:
        print("QTIP_DIED_EARLY", flush=True); break
else:
    print("QTIP_HEALTH_TIMEOUT", flush=True)
print("DONE_CLOSEOUT", flush=True)
