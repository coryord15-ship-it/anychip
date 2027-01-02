import json, os, subprocess, sys, threading, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK_BENCH = r"D:\YourProject\moe-arm2\vulkan-official\b12843\llama-bench.exe"
LEM_BENCH = (r"D:\YourProject\moe-arm2\lemonade-b1391\build"
             r"\llama-bench.exe")
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
SPILL_MB = 1000.0

def log(*a):
    print(*a, flush=True)

def ps(cmd, timeout=120):
    r = subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                       capture_output=True, text=True, timeout=timeout)
    return r.stdout

def gpu_mem():
    out = ps("$d=(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage')"
             ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
             "$s=(Get-Counter '\\GPU Adapter Memory(*)\\Shared Usage')"
             ".CounterSamples|Measure-Object -Property CookedValue -Sum;"
             "Write-Output ([math]::Round($d.Sum/1MB,1));"
             "Write-Output ([math]::Round($s.Sum/1MB,1))")
    lines = [x.strip() for x in out.strip().splitlines() if x.strip()]
    return float(lines[0]), float(lines[1])

def free_ram_gb():
    out = ps("$o=Get-CimInstance Win32_OperatingSystem;"
             "Write-Output ([math]::Round($o.FreePhysicalMemory/1MB,2))")
    return float(out.strip().splitlines()[-1])

def llama_procs():
    out = subprocess.run(["tasklist"], capture_output=True, text=True,
                         timeout=60).stdout.lower()
    return [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in out]

def gate(tag):
    try:
        ram = free_ram_gb()
        ded, shr = gpu_mem()
        procs = llama_procs()
    except Exception as e:
        log(f"GATE {tag}: ERROR {e}")
        return False, {}
    ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs
    info = {"ram_free_gb": ram, "ded_mb": ded, "shr_mb": shr,
            "llama_procs": procs}
    log(f"GATE {tag}: {'PASS' if ok else 'FAIL'} {info}")
    return ok, info

def wait_gate(tag, max_s=300):
    t0 = time.time()
    while True:
        ok, info = gate(tag)
        if ok:
            return True, info
        if time.time() - t0 > max_s:
            return False, info
        time.sleep(15)

def run_bench(engine, bench, depth, kill_on_spill):
    """One tg128 arm at one depth. Fresh process."""
    label = f"{engine} d{depth}"
    cmd = [bench, "-m", MODEL, "-ngl", "99", "-fa", "1",
           "-ctk", "q8_0", "-ctv", "q8_0",
           "-p", "0", "-n", "128", "-d", str(depth), "-r", "3",
           "-o", "json"]
    log(f"RUN {label}: {' '.join(cmd[1:])}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    max_shr = [0.0]
    spilled = threading.Event()
    stop = threading.Event()
    def sampler():
        while not stop.is_set():
            try:
                _, shr = gpu_mem()
                if shr > max_shr[0]:
                    max_shr[0] = shr
                if shr > SPILL_MB:
                    spilled.set()
                    if kill_on_spill:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        return
            except Exception:
                pass
            stop.wait(4)
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    try:
        out, err = proc.communicate(timeout=1200)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        stop.set()
        log(f"RUN {label}: TIMEOUT")
        return {"engine": engine, "depth": depth, "ok": False,
                "reason": "timeout", "max_shr_mb": round(max_shr[0], 1)}
    stop.set()
    rc = proc.returncode
    res = {"engine": engine, "depth": depth, "ok": False, "rc": rc,
           "max_shr_mb": round(max_shr[0], 1),
           "spill_flag": bool(spilled.is_set())}
    if spilled.is_set() and kill_on_spill:
        res["reason"] = "spill-abort"
        log(f"RUN {label}: SPILL ABORT shared>{SPILL_MB:.0f} MB "
            f"(peak {max_shr[0]:.0f})")
        return res
    if rc != 0:
        res["reason"] = f"rc={rc}"
        res["tail"] = (out + err)[-600:]
        log(f"RUN {label}: FAIL rc={rc} tail={(out + err)[-300:]}")
        return res
    try:
        rows = json.loads(out[out.index("["):])
    except Exception as e:
        res["reason"] = f"parse: {e}"
        res["tail"] = out[-600:]
        log(f"RUN {label}: PARSE FAIL {e}")
        return res
    tg = None
    for row in rows:
        if row.get("n_gen") == 128 and row.get("n_prompt") == 0:
            if row.get("n_depth", depth) == depth:
                tg = row
    if tg is None:
        res["reason"] = "no tg row"
        res["tail"] = out[-600:]
        return res
    res.update({"ok": True, "tg128": tg.get("avg_ts"),
                "tg128_std": tg.get("stddev_ts")})
    if spilled.is_set():
        res["spilled"] = True
        log(f"RUN {label}: tg128={tg.get('avg_ts')} but SPILLED "
            f"(peak shared {max_shr[0]:.0f} MB) -- marked")
    else:
        log(f"RUN {label}: tg128={tg.get('avg_ts')} "
            f"+/-{tg.get('stddev_ts')} max_shr={max_shr[0]:.0f} MB")
    return res

def arm(engine, bench, depth, kill_on_spill=False):
    r = {"engine": engine, "depth": depth, "ok": False,
         "reason": "gate never passed"}
    for attempt in (1, 2):
        ok, info = wait_gate(f"{engine}-d{depth}#{attempt}")
        if not ok:
            continue
        r = run_bench(engine, bench, depth, kill_on_spill)
        r["gate"] = info
        r["attempt"] = attempt
        if r["ok"] or r.get("reason") == "spill-abort":
            return r
        log(f"ARM {engine} d{depth}: invalid ({r.get('reason')}), "
            f"{'rerunning' if attempt == 1 else 'giving up'}")
        time.sleep(20)
    return r

results = []
log("=== DEPTH BENCH START ===")
log("VK bench exists:", os.path.exists(VK_BENCH))
log("LEM bench exists:", os.path.exists(LEM_BENCH))
log("model exists:", os.path.exists(MODEL))

for depth in (0, 8192, 16384):
    results.append(arm("vulkan", VK_BENCH, depth))
    results.append(arm("lemonade", LEM_BENCH, depth))

log("=== 32768 ATTEMPTS (spill = kill + mark) ===")
for engine, bench in (("vulkan", VK_BENCH), ("lemonade", LEM_BENCH)):
    results.append(arm(engine, bench, 32768, kill_on_spill=True))

log("=== FINAL GATE ===")
wait_gate("final", max_s=120)
log("===SUMMARY===")
print(json.dumps(results, indent=1), flush=True)
log("===END SUMMARY===")
log("DEPTH BENCH DONE")
