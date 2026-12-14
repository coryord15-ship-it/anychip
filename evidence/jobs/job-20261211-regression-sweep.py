import subprocess, os, re, json, time
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
for pat in ["llama-server", "ggml-rpc-server", "llama-bench", "llama-cli", "proof1201"]:
    run(f"pkill -f '[{pat[0]}]{pat[1:]}'")
deadline = time.time() + 120; down = False
while time.time() < deadline:
    v = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -iE 'Used Memory'")
    nums = []
    for line in v.split("\n"):
        try: nums.append(int(line.rsplit(":", 1)[1].strip()) // 1048576)
        except Exception: pass
    ps = run("pgrep -a -f '[l]lama-server' | head -2")
    if len(nums) >= 3 and nums[0] < 1000 and not ps: down = True; break
    time.sleep(3)
print("QTIP_DOWN" if down else "QTIP_DOWN_FAIL", flush=True)
TOOL = "/home/user/joe-link/gap-probe/proof1201"; SIDE = "/home/user/hipblaslt-override/library"
def pick(m, n, k, override):
    env = dict(os.environ)
    if override: env["HIPBLASLT_TENSILE_LIBPATH"] = SIDE
    else: env.pop("HIPBLASLT_TENSILE_LIBPATH", None)
    p = subprocess.run([TOOL, str(m), str(n), str(k)], capture_output=True, text=True, env=env, timeout=300)
    mm = re.search(r"defaultId=([0-9a-fA-F]+)", p.stdout + p.stderr)
    return mm.group(1).lower()[:8] if mm else None
FIXED = {(128,2048),(256,2048),(512,2048),(640,2048),(768,2048),(896,2048),(1024,2048),(3712,2048),
         (128,4096),(256,4096),(640,4096),(768,4096),(896,4096),(1024,4096)}
WINNER = {(128,2048):"5c540100",(256,2048):"9c4f0100",(512,2048):"a04f0100",(640,2048):"cf4f0100",
          (768,2048):"d84f0100",(896,2048):"a04f0100",(1024,2048):"a04f0100",(3712,2048):"f74f0100",
          (128,4096):"e24f0100",(256,4096):"a04f0100",(640,4096):"e54f0100",(768,4096):"f74f0100",
          (896,4096):"f74f0100",(1024,4096):"fa4f0100"}
results = {"changed_nonfixed": [], "fixed_wrong": [], "checked": 0}
Ms = list(range(128, 8192+1, 128))
for band in (2048, 4096):
    for m in Ms:
        s = pick(m, band, band, False); o = pick(m, band, band, True)
        results["checked"] += 1
        key = (m, band)
        if key in FIXED:
            if o != WINNER[key]: results["fixed_wrong"].append([m, band, s, o])
        elif s != o:
            results["changed_nonfixed"].append([m, band, s, o])
    print(f"band {band} done: checked={results['checked']} changed_nonfixed={len(results['changed_nonfixed'])} fixed_wrong={len(results['fixed_wrong'])}", flush=True)
# adjacent odd shapes (generality probe): picks must be unchanged by the override
odd = []
for m in (129, 1000, 3711, 3713, 2047):
    s = pick(m, 2048, 2048, False); o = pick(m, 2048, 2048, True)
    odd.append([m, s, o, s == o])
results["odd_shapes"] = odd
json.dump(results, open("/home/user/tools/hipblaslt-kernel-pick/regression-sweep-20261211.json", "w"), indent=1)
print("REGRESSION:", json.dumps({k: results[k] for k in ("checked", "changed_nonfixed", "fixed_wrong")}), flush=True)
print("ODD:", json.dumps(odd), flush=True)
# restore Q-tip
LLAMA = "/home/user/src/llama.cpp"; SRV = f"{LLAMA}/build-hip-rpc-dual/bin/llama-server"
MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOGF = "/home/user/joe-link/gap-probe/qtip-server.log"
run(f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m '{MODEL}' -ngl 99 --n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on --host 0.0.0.0 --port 8080 > {LOGF} 2>&1 < /dev/null & echo started", timeout=90)
healthy = False
for t in range(0, 601, 30):
    time.sleep(30)
    h = run("curl -s --max-time 5 http://127.0.0.1:8080/health")
    if "ok" in h: healthy = True; print(f"QTIP_HEALTHY ~{t+30}s", flush=True); break
print("DONE_REGRESSION", flush=True)
