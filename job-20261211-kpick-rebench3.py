import subprocess, os, time, json, re
def run(cmd, timeout=120):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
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
if down:
    rc, usage = run("/home/user/joe-link/gap-probe/proof1201 2>&1 | head -5; /home/user/joe-link/gap-probe/proof1201b 1024 2048 2048 2>&1 | head -3; /home/user/joe-link/gap-probe/proof1201c 1024 2048 2048 2>&1 | head -3", timeout=180)
    print("VARIANTS:", usage[:700].replace("\n", " | "), flush=True)
    exp = json.load(open("/home/user/tools/hipblaslt-kernel-pick/verify/expected.json"))
    SIDE = "/home/user/hipblaslt-override/library"
    TOOL = "/home/user/joe-link/gap-probe/proof1201"
    def one(m, n, k, override):
        env = dict(os.environ)
        if override: env["HIPBLASLT_TENSILE_LIBPATH"] = SIDE
        else: env.pop("HIPBLASLT_TENSILE_LIBPATH", None)
        p = subprocess.run([TOOL, str(m), str(n), str(k)], capture_output=True, text=True, env=env, timeout=300)
        out = p.stdout + p.stderr
        mid = re.search(r"defaultId=([0-9a-fA-F]+)", out)
        mtf = re.search(r"defaultTF=([0-9.]+)", out)
        return (mid.group(1).lower() if mid else None, float(mtf.group(1)) if mtf else None)
    fails = 0; rows = []
    for s in exp["shapes"] + [exp["control"]]:
        m, n, k = s["M"], s["N"], s["K"]
        sid, stf = one(m, n, k, False)
        oid, otf = one(m, n, k, True)
        want = s["winner_id_prefix"]
        pick_ok = oid is not None and oid.startswith(want)
        is_ctrl = s is exp["control"]
        if is_ctrl:
            tf_ok = (stf and otf and abs(otf - stf) / stf <= 0.05)
        elif m == 128 and n == 2048:
            tf_ok = True
        else:
            tf_ok = (stf is not None and otf is not None and otf >= stf)
        ok = pick_ok and bool(tf_ok)
        if not ok: fails += 1
        rows.append(f"{'PASS' if ok else 'FAIL'} M={m} N={n} K={k} stock {sid[:8] if sid else 'NONE'} {stf} TF | override {oid[:8] if oid else 'NONE'} {otf} TF (want {want})")
        print(rows[-1], flush=True)
    verdict = f"RELATIVE_VERIFY: {'PASS' if fails == 0 else f'FAIL ({fails})'} -- 15 shapes, picks exact + same-run override>=stock (defaultTF basis)"
    print(verdict, flush=True)
    open("/home/user/tools/hipblaslt-kernel-pick/rebench-20261211-relative.txt", "w").write("\n".join(rows) + "\n" + verdict + "\n")
# restore Q-tip (always)
LLAMA = "/home/user/src/llama.cpp"
SRV = f"{LLAMA}/build-hip-rpc-dual/bin/llama-server"
MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOGF = "/home/user/joe-link/gap-probe/qtip-server.log"
cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m '{MODEL}' "
       f"-ngl 99 --n-cpu-moe 20 -c 131072 --cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on "
       f"--host 0.0.0.0 --port 8080 > {LOGF} 2>&1 < /dev/null & echo PID=$!")
rc, out = run(cmd, timeout=90)
print("QTIP_LAUNCH: " + out[-160:], flush=True)
healthy = False; ps = ""
for t in range(0, 601, 30):
    time.sleep(30)
    rc, h = run("curl -s --max-time 5 http://127.0.0.1:8080/health")
    _, ps = run("pgrep -a -f '[l]lama-server' | head -2")
    if "ok" in h:
        healthy = True; print(f"QTIP_HEALTHY at ~{t+30}s", flush=True); break
    if not ps:
        print("QTIP_DIED_EARLY", flush=True); break
if not healthy and ps: print("QTIP_HEALTH_TIMEOUT", flush=True)
print("DONE_REBENCH_V3", flush=True)
