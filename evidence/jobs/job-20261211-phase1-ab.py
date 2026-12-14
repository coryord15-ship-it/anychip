import subprocess, os, time, json, re, statistics
def run(cmd, timeout=120):
    env = dict(os.environ); env["PATH"] = "/opt/rocm/bin:" + env.get("PATH","")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout+p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"
OUT = {"shapes": {}, "meta": {}}
# ---- state capture ----
rc, smi = run("rocm-smi -d 0 --showclocks --showpower --showtemp --showperflevel 2>/dev/null | head -30")
OUT["meta"]["smi_before"] = smi[:800]
rc, pci = run("lspci -s $(lspci | grep -iE 'VGA|Display' | grep -i amd | head -1 | cut -d' ' -f1) -vv 2>/dev/null | grep -iE 'LnkSta|LnkCap' | head -4")
OUT["meta"]["pcie"] = pci[:300]
rc, kern = run("uname -r; ls /lib/firmware/amdgpu/ 2>/dev/null | grep -iE 'gc_12|mes|sdma' | head -8; cat /opt/rocm-7.2.4/.info/version 2>/dev/null || ls /opt/rocm-7.2.4/.info/ 2>/dev/null")
OUT["meta"]["kernel_fw"] = kern[:600]
print("STATE:", json.dumps(OUT["meta"])[:900], flush=True)
# ---- retro hunt: Dec 11 logs for 3712 stock pick ----
rc, retro = run("grep -rIl '3712' /home/user/joe-link/ /home/user/tools/ 2>/dev/null | head -10; echo ---; grep -rh '3712' /home/user/joe-link/gap-probe/*.log /home/user/joe-link/gap-probe/*.txt 2>/dev/null | grep -iE 'default|id=' | head -6")
OUT["meta"]["retro_3712"] = retro[:700]
print("RETRO3712:", retro[:700], flush=True)
# ---- unload Q-tip ----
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
    rc, pl = run("sudo rocm-smi -d 0 --setperflevel high 2>&1 | head -3; rocm-smi -d 0 --showperflevel 2>/dev/null | head -3")
    OUT["meta"]["perflevel_set"] = pl[:200]; print("PERFLEVEL:", pl[:200], flush=True)
    SLOG = "/home/user/tools/hipblaslt-kernel-pick/ab-sampler-20261211.log"
    run(f"rm -f {SLOG}")
    sampler = subprocess.Popen(["bash", "-c", f"while true; do echo \"=== $(date +%s)\"; rocm-smi -d 0 --showclocks --showpower --showtemp 2>/dev/null; sleep 2; done >> {SLOG}"])
    TOOL = "/home/user/joe-link/gap-probe/proof1201"; SIDE = "/home/user/hipblaslt-override/library"
    def once(m, n, k, override):
        env = dict(os.environ)
        if override: env["HIPBLASLT_TENSILE_LIBPATH"] = SIDE
        else: env.pop("HIPBLASLT_TENSILE_LIBPATH", None)
        p = subprocess.run([TOOL, str(m), str(n), str(k)], capture_output=True, text=True, env=env, timeout=300)
        out = p.stdout + p.stderr
        mid = re.search(r"defaultId=([0-9a-fA-F]+)", out); mtf = re.search(r"defaultTF=([0-9.]+)", out)
        return (mid.group(1).lower()[:8] if mid else None, float(mtf.group(1)) if mtf else None)
    def med_iqr(xs):
        xs = sorted(x for x in xs if x)
        if not xs: return None
        q = statistics.quantiles(xs, n=4) if len(xs) >= 4 else [xs[0], xs[-1]]
        return {"median": round(statistics.median(xs), 2), "iqr": [round(q[0], 2), round(q[2], 2)], "all": [round(x, 1) for x in xs]}
    SHAPES = [(2048, 4096, 4096, "control"), (3712, 2048, 2048, "swing"), (1024, 2048, 2048, "worst"), (1024, 4096, 4096, "big"), (128, 2048, 2048, "wash"), (256, 4096, 4096, "mid")]
    for (m, n, k, tag) in SHAPES:
        s_ids, o_ids, s_tf, o_tf = [], [], [], []
        for r in range(8):
            order = [False, True] if r % 2 == 0 else [True, False]
            for ov in order:
                i, t = once(m, n, k, ov)
                (o_ids if ov else s_ids).append(i); (o_tf if ov else s_tf).append(t)
        rec = {"stock_ids": sorted(set(s_ids)), "override_ids": sorted(set(o_ids)), "stock": med_iqr(s_tf), "override": med_iqr(o_tf)}
        OUT["shapes"][f"{m}x{n}x{k}"] = rec
        print(f"AB {tag} M={m} N={n}: stock ids {rec['stock_ids']} med {rec['stock']['median'] if rec['stock'] else None} | override ids {rec['override_ids']} med {rec['override']['median'] if rec['override'] else None}", flush=True)
    # fresh-process spawn test on control, stock, after idle
    time.sleep(20)
    fresh = []
    for _ in range(5):
        i, t = once(2048, 4096, 4096, False); fresh.append(t)
    OUT["fresh_process_control_stock"] = fresh
    print("FRESH5:", fresh, flush=True)
    sampler.terminate()
    rc, slog = run(f"cat {SLOG}")
    sclk = [int(x) for x in re.findall(r"sclk clock level: \d+ \((\d+)Mhz\)", slog)]
    pwr = [float(x) for x in re.findall(r"Average Graphics Package Power \(W\): ([0-9.]+)", slog)]
    tmp = [float(x) for x in re.findall(r"Temperature \(Sensor edge\) \(C\): ([0-9.]+)", slog)]
    mclk = [int(x) for x in re.findall(r"mclk clock level: \d+ \((\d+)Mhz\)", slog)]
    OUT["telemetry"] = {"sclk_mhz_mean": round(statistics.mean(sclk), 0) if sclk else None, "sclk_mhz_max": max(sclk) if sclk else None,
                        "mclk_mhz_max": max(mclk) if mclk else None, "power_w_mean": round(statistics.mean(pwr), 1) if pwr else None,
                        "power_w_max": max(pwr) if pwr else None, "temp_c_max": max(tmp) if tmp else None, "samples": len(sclk)}
    print("TELEMETRY:", json.dumps(OUT["telemetry"]), flush=True)
    run("sudo rocm-smi -d 0 --setperflevel auto 2>&1 | head -2")
    json.dump(OUT, open("/home/user/tools/hipblaslt-kernel-pick/ab-20261211.json", "w"), indent=1)
    print("AB_SAVED", flush=True)
# ---- restore Q-tip ----
LLAMA = "/home/user/src/llama.cpp"; SRV = f"{LLAMA}/build-hip-rpc-dual/bin/llama-server"
MODEL = "/mnt/win-c/Users/coryo/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
LOGF = "/home/user/joe-link/gap-probe/qtip-server.log"
cmd = (f"cd {LLAMA} && HIP_VISIBLE_DEVICES=0 setsid nohup {SRV} -m '{MODEL}' -ngl 99 --n-cpu-moe 20 -c 131072 "
       f"--cache-type-k q8_0 --cache-type-v q8_0 --flash-attn on --host 0.0.0.0 --port 8080 > {LOGF} 2>&1 < /dev/null & echo PID=$!")
rc, out = run(cmd, timeout=90); print("QTIP_LAUNCH: " + out[-120:], flush=True)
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
print("DONE_PHASE1", flush=True)
