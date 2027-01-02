import json, os, subprocess, sys, threading, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK_BENCH = r"D:\YourProject\moe-arm2\vulkan-official\b12843\llama-bench.exe"
IQ3 = (r"D:\YourProject\moe-arm2\formats"
       r"\Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
DEPTH = 32768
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

def run_bench(tag, model):
    """One fresh llama-bench process at depth 32768: pp512 + tg128 rows.
    Samples dedicated+shared GPU memory throughout; kills and marks if
    shared crosses the depth link's 1000 MB spill line."""
    cmd = [VK_BENCH, "-m", model, "-ngl", "99", "-fa", "1",
           "-ctk", "q8_0", "-ctv", "q8_0",
           "-p", "512", "-n", "128", "-d", str(DEPTH), "-r", "3",
           "-o", "json"]
    log(f"RUN {tag}: {' '.join(cmd[1:])}")
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    peak = {"ded": 0.0, "shr": 0.0}
    trace = []
    spilled = threading.Event()
    stop = threading.Event()
    def sampler():
        while not stop.is_set():
            try:
                ded, shr = gpu_mem()
                el = round(time.time() - t0, 1)
                trace.append([el, ded, shr])
                if ded > peak["ded"]:
                    peak["ded"] = ded
                if shr > peak["shr"]:
                    peak["shr"] = shr
                if shr > SPILL_MB:
                    spilled.set()
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    return
            except Exception:
                pass
            stop.wait(3)
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    try:
        out, err = proc.communicate(timeout=1500)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        stop.set()
        log(f"RUN {tag}: TIMEOUT")
        return {"tag": tag, "ok": False, "reason": "timeout",
                "peak_ded_mb": round(peak["ded"], 1),
                "peak_shr_mb": round(peak["shr"], 1), "trace": trace}
    stop.set()
    rc = proc.returncode
    res = {"tag": tag, "ok": False, "rc": rc,
           "peak_ded_mb": round(peak["ded"], 1),
           "peak_shr_mb": round(peak["shr"], 1),
           "spill_flag": bool(spilled.is_set()), "trace": trace,
           "wall_s": round(time.time() - t0, 1)}
    if spilled.is_set():
        res["reason"] = "spill-abort"
        log(f"RUN {tag}: SPILL ABORT shared>{SPILL_MB:.0f} MB "
            f"(peak {peak['shr']:.0f})")
        return res
    if rc != 0:
        res["reason"] = f"rc={rc}"
        res["tail"] = (out + err)[-600:]
        log(f"RUN {tag}: FAIL rc={rc} tail={(out + err)[-300:]}")
        return res
    try:
        rows = json.loads(out[out.index("["):])
    except Exception as e:
        res["reason"] = f"parse: {e}"
        res["tail"] = out[-600:]
        log(f"RUN {tag}: PARSE FAIL {e}")
        return res
    pp = tg = None
    for row in rows:
        if row.get("n_depth", DEPTH) != DEPTH:
            continue
        if row.get("n_prompt") == 512 and row.get("n_gen") == 0:
            pp = row
        if row.get("n_gen") == 128 and row.get("n_prompt") == 0:
            tg = row
    if tg is None:
        res["reason"] = "no tg row"
        res["tail"] = out[-600:]
        return res
    res.update({"ok": True,
                "tg128": tg.get("avg_ts"), "tg128_std": tg.get("stddev_ts"),
                "pp512": pp.get("avg_ts") if pp else None,
                "pp512_std": pp.get("stddev_ts") if pp else None})
    log(f"RUN {tag}: tg128={res['tg128']} +/-{res['tg128_std']} "
        f"pp512={res['pp512']} peak_ded={peak['ded']:.0f} MB "
        f"peak_shr={peak['shr']:.0f} MB wall={res['wall_s']}s")
    return res

def arm(tag, model):
    r = {"tag": tag, "ok": False, "reason": "gate never passed"}
    for attempt in (1, 2):
        ok, info = wait_gate(f"{tag}#{attempt}")
        if not ok:
            continue
        r = run_bench(tag, model)
        r["gate"] = info
        r["attempt"] = attempt
        if r["ok"] or r.get("reason") == "spill-abort":
            return r
        log(f"ARM {tag}: invalid ({r.get('reason')}), "
            f"{'rerunning' if attempt == 1 else 'giving up'}")
        time.sleep(20)
    return r

def slim(r):
    """Drop the full trace from the summary; keep every ~10th sample."""
    r = dict(r)
    tr = r.get("trace") or []
    r["trace_every10th"] = tr[::10]
    r.pop("trace", None)
    return r

results = {}
log("=== E6 IQ3 32K START ===")
log("VK bench exists:", os.path.exists(VK_BENCH))
log("IQ3 exists:", os.path.exists(IQ3),
    os.path.getsize(IQ3) if os.path.exists(IQ3) else None)
log("Q3 exists:", os.path.exists(Q3))

iq3 = arm("iq3", IQ3)
results["iq3"] = iq3

if iq3["ok"]:
    log("DECISION: IQ3 completed without crossing the spill line -- "
        "result unambiguous (FIT). Q3 confirmation arm SKIPPED.")
    results["q3_arm"] = "skipped - IQ3 fit unambiguous"
elif iq3.get("reason") == "spill-abort":
    log("DECISION: IQ3 spill-aborted -- result unambiguous (SPILL). "
        "Q3 confirmation arm SKIPPED.")
    results["q3_arm"] = "skipped - IQ3 spill unambiguous"
else:
    log("DECISION: IQ3 result ambiguous "
        f"({iq3.get('reason')}) -- running Q3 confirmation arm.")
    results["q3"] = arm("q3-confirm", Q3)
    results["q3_arm"] = "ran - IQ3 ambiguous"

log("=== FINAL GATE ===")
wait_gate("final", max_s=120)
log("===SUMMARY===")
print(json.dumps({k: (slim(v) if isinstance(v, dict) else v)
                  for k, v in results.items()}, indent=1), flush=True)
log("===END SUMMARY===")
log("E6 IQ3 32K DONE")
