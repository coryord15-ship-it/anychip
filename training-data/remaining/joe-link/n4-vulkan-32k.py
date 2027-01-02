import json, os, subprocess, sys, threading, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK_BENCH = r"D:\YourProject\moe-arm2\vulkan-official\b12843\llama-bench.exe"
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
DEPTH = 32768
WIN_SHARED_MB = 250.0     # Bob's N4 win line: peak shared < 250 MB
WIN_TG = 86.5             # Bob's N4 win line: tg > 86.5 tok/s (Lemonade)
SPILL_FLAG_MB = 1000.0    # comparability flag with earlier depth jobs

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

VARIANTS = [
    ("A_ctv-q4_0", ["-ctk", "q8_0", "-ctv", "q4_0"]),
    ("B_ctv-q5_1", ["-ctk", "q8_0", "-ctv", "q5_1"]),
    ("C_q8_0-ub256", ["-ctk", "q8_0", "-ctv", "q8_0", "-ub", "256"]),
]

def run_bench(label, extra):
    """One tg128 arm at depth 32768. Fresh process. No kill-on-spill:
    N4 needs the actual tg and peak shared even when it spills."""
    cmd = [VK_BENCH, "-m", MODEL, "-ngl", "99", "-fa", "1"] + extra + [
           "-p", "0", "-n", "128", "-d", str(DEPTH), "-r", "3",
           "-o", "json"]
    log(f"RUN {label}: {' '.join(cmd[1:])}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    max_shr = [0.0]
    max_ded = [0.0]
    stop = threading.Event()
    def sampler():
        while not stop.is_set():
            try:
                ded, shr = gpu_mem()
                if shr > max_shr[0]:
                    max_shr[0] = shr
                if ded > max_ded[0]:
                    max_ded[0] = ded
            except Exception:
                pass
            stop.wait(2)
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    try:
        out, err = proc.communicate(timeout=1800)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        stop.set()
        log(f"RUN {label}: TIMEOUT")
        return {"variant": label, "ok": False, "reason": "timeout",
                "peak_shared_mb": round(max_shr[0], 1),
                "peak_ded_mb": round(max_ded[0], 1)}
    stop.set()
    rc = proc.returncode
    res = {"variant": label, "ok": False, "rc": rc,
           "peak_shared_mb": round(max_shr[0], 1),
           "peak_ded_mb": round(max_ded[0], 1),
           "spill_flag": bool(max_shr[0] > SPILL_FLAG_MB)}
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
            if row.get("n_depth", DEPTH) == DEPTH:
                tg = row
    if tg is None:
        res["reason"] = "no tg row"
        res["tail"] = out[-600:]
        return res
    res.update({"ok": True, "tg128": tg.get("avg_ts"),
                "tg128_std": tg.get("stddev_ts")})
    res["win"] = bool(res["peak_shared_mb"] < WIN_SHARED_MB
                      and (tg.get("avg_ts") or 0) > WIN_TG)
    log(f"RUN {label}: tg128={tg.get('avg_ts')} "
        f"+/-{tg.get('stddev_ts')} peak_shared={max_shr[0]:.0f} MB "
        f"peak_ded={max_ded[0]:.0f} MB win={res['win']}")
    return res

def arm(label, extra):
    r = {"variant": label, "ok": False, "reason": "gate never passed"}
    for attempt in (1, 2):
        ok, info = wait_gate(f"{label}#{attempt}")
        if not ok:
            continue
        r = run_bench(label, extra)
        r["gate"] = info
        r["attempt"] = attempt
        if r["ok"] or r.get("rc") not in (None,):
            # a completed run or a hard crash is a result; only
            # transient failures (timeout/parse) get the retry
            if r["ok"] or r.get("reason", "").startswith("rc="):
                return r
        log(f"ARM {label}: invalid ({r.get('reason')}), "
            f"{'rerunning' if attempt == 1 else 'giving up'}")
        time.sleep(20)
    return r

results = []
log("=== N4 VULKAN 32K START ===")
log("VK bench exists:", os.path.exists(VK_BENCH))
log("model exists:", os.path.exists(MODEL))

for label, extra in VARIANTS:
    results.append(arm(label, extra))

log("=== FINAL GATE ===")
wait_gate("final", max_s=120)
log("===SUMMARY===")
print(json.dumps(results, indent=1), flush=True)
log("===END SUMMARY===")
log("N4 DONE")
