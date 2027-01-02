import subprocess, os, time, sys
def run(cmd, timeout=120):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
BOXHOME = "~"
LLAMA = f"{BOXHOME}/src/llama.cpp"
SRV = f"{LLAMA}/build-hip-mgr/bin/llama-server"
MODEL = "~/models/qwen3-30b-a3b-instruct-2507/Qwen3-30B-A3B-Instruct-2507-Q5_K_M.gguf"
COMBO = f"{BOXHOME}/rocblas-combo-install/lib"
LOGF = f"{BOXHOME}/joe-link/gap-probe/stage6-server.log"
rc, st = run(f"stat -c %s '{MODEL}'")
print("MODEL_BYTES: " + st, flush=True)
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
_, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\\[[0-9]\\].*Used' | head -4")
print("BASELINE_VRAM: " + v.replace("\n"," | "), flush=True)
_, fr = run("free -m | head -2")
print("BASELINE_RAM: " + fr.replace("\n"," | "), flush=True)
print(("CLEAN_START_PASS" if clean else "CLEAN_START_FAIL"), flush=True)
if not clean: sys.exit(0)
L0 = "|".join(str(i) for i in range(0, 24))
L1 = "|".join(str(i) for i in range(24, 48))
OT = f'blk\\.({L0})\\.ffn_.*_exps\\.weight=ROCm0,blk\\.({L1})\\.ffn_.*_exps\\.weight=ROCm1'
cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0,2 GGML_MGR_IGPU=1 GGML_MGR_DEBUG=1 "
       f"LD_LIBRARY_PATH={COMBO} setsid nohup {SRV} -m '{MODEL}' "
       f"--device ROCm0,ROCm1 --fit off -ngl 99 -ot \"{OT}\" "
       f"-c 8192 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 127.0.0.1 --port 8080 > {LOGF} 2>&1 < /dev/null & echo PID=$!")
rc, out = run(cmd, timeout=90)
print("LAUNCH: " + out[-200:], flush=True)
for t in range(0, 361, 30):
    time.sleep(30)
    rc, h = run("curl -s --max-time 5 http://127.0.0.1:8080/health")
    _, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\\[[0-9]\\].*Used' | head -4")
    _, fr = run("free -m | sed -n 2p")
    _, ps = run("pgrep -a -f '[l]lama-server' | head -2")
    vv = " / ".join(l.split(":")[-1].strip() for l in v.split("\n") if l)
    print(f"PROGRESS {t+30}s health={'OK' if 'ok' in h else 'wait'} vram[{vv}] ram[{fr.strip()[:60]}] srv={'alive' if ps else 'GONE'}", flush=True)
    if "ok" in h:
        print("SERVER_HEALTHY", flush=True); break
    if not ps:
        print("SERVER_DIED_EARLY", flush=True); break
_, tail = run(f"grep -av TensileLibrary {LOGF} | grep -aiE 'MGRDBG|error|abort|fail' | head -10")
print("SERVERLOG_ERR:\n" + tail[:1000], flush=True)
print("DONE_STAGE6_LAUNCH", flush=True)
