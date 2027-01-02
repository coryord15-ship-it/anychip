import json, os, subprocess, sys, threading, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK_BENCH = r"D:\YourProject\moe-arm2\vulkan-official\b12843\llama-bench.exe"
LEM_BENCH = (r"D:\YourProject\moe-arm2\lemonade-b1391\build"
             r"\llama-bench.exe")
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")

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

def wait_gate(tag, max_s=300):
    t0 = time.time()
    while True:
        try:
            ram = free_ram_gb()
            ded, shr = gpu_mem()
            procs = llama_procs()
        except Exception as e:
            log(f"GATE {tag}: ERROR {e}")
            ram, ded, shr, procs = 0, 9e9, 9e9, ["err"]
        ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs
        log(f"GATE {tag}: {'PASS' if ok else 'FAIL'} ram={ram} "
            f"ded={ded} shr={shr} procs={procs}")
        if ok:
            return True
        if time.time() - t0 > max_s:
            return False
        time.sleep(15)

def run_combined(engine, bench):
    label = f"{engine} combined-protocol"
    cmd = [bench, "-m", MODEL, "-ngl", "99", "-fa", "1",
           "-ctk", "q8_0", "-ctv", "q8_0",
           "-p", "512,4096", "-n", "128", "-d", "0,8192", "-r", "3",
           "-o", "json"]
    log(f"RUN {label}")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    series = []
    stop = threading.Event()
    def sampler():
        while not stop.is_set():
            try:
                ded, shr = gpu_mem()
                series.append((round(time.time() - t0, 1), ded, shr))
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
        return {"engine": engine, "ok": False, "reason": "timeout"}
    stop.set()
    res = {"engine": engine, "rc": proc.returncode,
           "series": series,
           "peak_shr": max((s[2] for s in series), default=0),
           "peak_ded": max((s[1] for s in series), default=0)}
    log(f"RUN {label}: rc={proc.returncode} "
        f"peak_ded={res['peak_ded']} peak_shr={res['peak_shr']}")
    for s in series:
        log(f"  t={s[0]}s ded={s[1]} shr={s[2]}")
    if proc.returncode != 0:
        res["ok"] = False
        res["reason"] = f"rc={proc.returncode}"
        res["tail"] = (out + err)[-600:]
        return res
    try:
        rows = json.loads(out[out.index("["):])
    except Exception as e:
        res["ok"] = False
        res["reason"] = f"parse: {e}"
        return res
    vals = {}
    for row in rows:
        key = (row.get("n_prompt"), row.get("n_gen"),
               row.get("n_depth"))
        vals[str(key)] = (row.get("avg_ts"), row.get("stddev_ts"))
    res["rows"] = vals
    res["ok"] = True
    log(f"RUN {label}: rows={vals}")
    return res

results = []
log("=== COMBINED-PROTOCOL REPLICATION START ===")
for engine, bench in (("lemonade", LEM_BENCH), ("vulkan", VK_BENCH)):
    if not wait_gate(f"{engine}-combined"):
        results.append({"engine": engine, "ok": False,
                        "reason": "gate never passed"})
        continue
    results.append(run_combined(engine, bench))
    time.sleep(10)

wait_gate("final", max_s=120)
log("===SUMMARY===")
print(json.dumps(results, indent=1), flush=True)
log("===END SUMMARY===")
log("REPLICATION DONE")
