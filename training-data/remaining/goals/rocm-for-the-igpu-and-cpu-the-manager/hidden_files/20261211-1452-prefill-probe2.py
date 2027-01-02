import subprocess, os, time, sys, json, urllib.request
def run(cmd, timeout=600):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
LLAMA = "~/src/llama.cpp"
SRV = f"{LLAMA}/build-hip-rpc-dual/bin/llama-server"
MODEL = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOGF = "~/joe-link/gap-probe/prefill-probe-server.log"
rc, helpout = run(f"{LLAMA}/build-hip-rpc-dual/bin/llama-bench --help 2>&1 | grep -aiE 'moe' | head -4")
print("BENCH_MOE_FLAGS: " + (helpout if helpout else "(none)"), flush=True)
for pat in ["llama-server", "ggml-rpc-server", "llama-bench", "llama-cli"]:
    run(f"pkill -f '[{pat[0]}]{pat[1:]}'")
time.sleep(3)
cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m '{MODEL}' "
       f"-ngl 99 --n-cpu-moe 20 -c 8192 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 127.0.0.1 --port 8080 > {LOGF} 2>&1 < /dev/null & echo PID=$!")
rc, out = run(cmd, timeout=90)
print("LAUNCH: " + out[-160:], flush=True)
healthy = False
for t in range(0, 601, 30):
    time.sleep(30)
    rc, h = run("curl -s --max-time 5 http://127.0.0.1:8080/health")
    _, ps = run("pgrep -a -f '[l]lama-server' | head -2")
    if "ok" in h:
        print(f"SERVER_HEALTHY at ~{t+30}s", flush=True); healthy = True; break
    if not ps:
        print("SERVER_DIED_EARLY", flush=True); break
if healthy:
    _, v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'GPU\\[[0-9]\\].*Used' | head -4")
    _, fr = run("free -m | sed -n 2p")
    print("LOADED_VRAM: " + " / ".join(l.split(":")[-1].strip() for l in v.split("\n") if l), flush=True)
    print("LOADED_RAM: " + fr.strip()[:70], flush=True)
    para = ("The quick brown fox jumps over the lazy dog. Pack my box with five dozen liquor jugs. "
            "How vexingly quick daft zebras jump! Sphinx of black quartz, judge my vow. ")
    def timed(nrep, tag):
        prompt = para * nrep
        body = json.dumps({"prompt": prompt, "n_predict": 16, "temperature": 0, "cache_prompt": False}).encode()
        req = urllib.request.Request("http://127.0.0.1:8080/completion", data=body, headers={"Content-Type":"application/json"})
        t0 = time.time()
        with urllib.request.urlopen(req, timeout=1200) as r:
            d = json.loads(r.read().decode())
        dt = time.time() - t0
        tm = d.get("timings", {})
        print(f"{tag}: prompt_n={tm.get('prompt_n')} pp={tm.get('prompt_per_second',0):.1f} tok/s tg={tm.get('predicted_per_second',0):.1f} wall={dt:.1f}s", flush=True)
    try:
        timed(28, "PROMPT_A(~2000tok)")
        timed(56, "PROMPT_B(~4000tok)")
    except Exception as e:
        print("TIMED_ERROR: " + str(e)[:200], flush=True)
run("pkill -f '[l]lama-server'")
for i in range(15):
    time.sleep(3)
    _, ps = run("pgrep -a -f '[l]lama-server' | head -2")
    if not ps: break
print("DONE_PREFILL_PROBE2", flush=True)
