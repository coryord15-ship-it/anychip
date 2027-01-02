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
MODEL = "~/.lmstudio/models/lmstudio-community/gpt-oss-20b-GGUF/gpt-oss-20b-MXFP4.gguf"
COMBO = f"{BOXHOME}/rocblas-combo-install/lib"
LOGF = f"{BOXHOME}/joe-link/gap-probe/stage5-server.log"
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
print(("CLEAN_START_PASS" if clean else "CLEAN_START_FAIL"), flush=True)
if not clean: sys.exit(0)
OT = 'blk\\.(0|1|2|3|4|5|6|7|8|9|10|11)\\.ffn_.*_exps\\.weight=ROCm1,blk\\.(12|13|14|15|16|17|18|19|20|21|22|23)\\.ffn_.*_exps\\.weight=CPU'
cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0,2 GGML_MGR_IGPU=1 GGML_MGR_DEBUG=1 "
       f"LD_LIBRARY_PATH={COMBO} setsid nohup {SRV} -m {MODEL} "
       f"--device ROCm0,ROCm1 --fit off -ngl 99 -ot \"{OT}\" "
       f"-c 8192 --flash-attn on --host 127.0.0.1 --port 8080 > {LOGF} 2>&1 < /dev/null & echo PID=$!")
rc, out = run(cmd, timeout=90)
print("LAUNCH: " + out[-200:], flush=True)
for t in range(0, 241, 20):
    time.sleep(20)
    rc, h = run("curl -s --max-time 5 http://127.0.0.1:8080/health")
    _, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\\[[0-9]\\].*Used' | head -4")
    _, ps = run("pgrep -a -f '[l]lama-server' | head -2")
    vv = " / ".join(l.split(":")[-1].strip() for l in v.split("\n") if l)
    print(f"PROGRESS {t+20}s health={'OK' if 'ok' in h else 'wait'} vram[{vv}] srv={'alive' if ps else 'GONE'}", flush=True)
    if "ok" in h:
        print("SERVER_HEALTHY", flush=True); break
    if not ps:
        print("SERVER_DIED_EARLY", flush=True); break
_, tail = run(f"grep -av TensileLibrary {LOGF} | grep -aiE 'MGRDBG|buffer size|offloaded|error|abort' | head -12")
print("SERVERLOG_KEY:\n" + tail[:1100], flush=True)
print("DONE_STAGE5_LAUNCH", flush=True)
