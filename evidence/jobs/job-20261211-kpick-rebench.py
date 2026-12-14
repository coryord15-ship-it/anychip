import subprocess, os, time, sys
def run(cmd, timeout=120):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

TOOL_DIR = "/home/user/tools/hipblaslt-kernel-pick"
PROOF = "/home/user/joe-link/gap-probe/proof1201"
VLOG = "/home/user/tools/hipblaslt-kernel-pick/verify-run-20261211.log"

# ---------- Phase 1: unload Q-tip ----------
for pat in ["llama-server", "ggml-rpc-server", "llama-bench", "llama-cli", "proof1201"]:
    run(f"pkill -f '[{pat[0]}]{pat[1:]}'")
deadline = time.time() + 120; down = False
while time.time() < deadline:
    _, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'Used Memory'")
    nums = []
    for line in v.split("\n"):
        try: nums.append(int(line.rsplit(":", 1)[1].strip()) // 1048576)
        except Exception: pass
    _, ps = run("pgrep -a -f '[l]lama-server' | head -2")
    if len(nums) >= 3 and nums[0] < 1000 and not ps:
        down = True; break
    time.sleep(3)
print("QTIP_DOWN" if down else "QTIP_DOWN_FAIL", flush=True)

verify_out = "SKIPPED"
if down:
    # ---------- Phase 2: probe one shape ----------
    rc, probe = run(f"cd {TOOL_DIR} && ./verify/verify.sh --proof-tool {PROOF} --probe 1024 2048 2048", timeout=300)
    print("PROBE_OUT_BEGIN", flush=True); print(probe[:1500], flush=True); print("PROBE_OUT_END", flush=True)
    parsed = [ln for ln in probe.split("\n") if ln and ln[0] in "0123456789abcdef" and " " in ln]
    probe_ok = len(parsed) >= 2 and all("NONE" not in ln for ln in parsed[:2])
    print("PROBE_OK" if probe_ok else "PROBE_PARSE_FAIL", flush=True)
    # ---------- Phase 3: full verify, log-polled for heartbeats ----------
    if probe_ok:
        run(f"rm -f {VLOG}")
        subprocess.Popen(["bash", "-c", f"cd {TOOL_DIR} && ./verify/verify.sh --proof-tool {PROOF} > {VLOG} 2>&1"])
        seen = 0; t0 = time.time()
        while time.time() - t0 < 2400:
            time.sleep(45)
            _, tail = run(f"wc -l < {VLOG} 2>/dev/null; tail -n +{seen+1} {VLOG} 2>/dev/null")
            lines = tail.split("\n")
            try: seen = int(lines[0])
            except Exception: pass
            new = "\n".join(lines[1:]).strip()
            if new: print(new[:1200], flush=True)
            _, done = run(f"grep -c '^VERIFY:' {VLOG} 2>/dev/null")
            if done.strip() == "1": break
            print(f"HB verify running {int(time.time()-t0)}s", flush=True)
        _, verify_out = run(f"cat {VLOG}")
    else:
        verify_out = "ABORTED_AT_PROBE"

print("VERIFY_LOG_BEGIN", flush=True); print(verify_out[:3000], flush=True); print("VERIFY_LOG_END", flush=True)

# ---------- Phase 4: restore Q-tip (always) ----------
LLAMA = "/home/user/src/llama.cpp"
SRV = f"{LLAMA}/build-hip-rpc-dual/bin/llama-server"
MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOGF = "/home/user/joe-link/gap-probe/qtip-server.log"
cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m '{MODEL}' "
       f"-ngl 99 --n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 0.0.0.0 --port 8080 > {LOGF} 2>&1 < /dev/null & echo PID=$!")
rc, out = run(cmd, timeout=90)
print("QTIP_LAUNCH: " + out[-160:], flush=True)
healthy = False
for t in range(0, 601, 30):
    time.sleep(30)
    rc, h = run("curl -s --max-time 5 http://127.0.0.1:8080/health")
    _, ps = run("pgrep -a -f '[l]lama-server' | head -2")
    if "ok" in h:
        healthy = True
        print(f"QTIP_HEALTHY at ~{t+30}s", flush=True); break
    if not ps:
        print("QTIP_DIED_EARLY", flush=True); break
if not healthy and ps:
    print("QTIP_HEALTH_TIMEOUT", flush=True)
print("DONE_REBENCH", flush=True)
