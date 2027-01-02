# n3-fusion.py -- Bob's test N3: how much is Vulkan kernel
# fusion buying on decode? b12843 llama-bench tg128, UD-Q3_K_XL.
# Arm A: default env. Arm B: GGML_VK_DISABLE_FUSION=1.
# Plus one perf-logger run in the fusion-OFF arm.
# Clean-machine gate before every arm; bench-reported timings
# only; shared-spill = discard + rerun behind a fresh gate.
# ASCII only.
import json, os, re, subprocess, sys, threading, time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BENCH = r"D:\YourProject\moe-arm2\vulkan-official\b12843\llama-bench.exe"
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
BASE_ARGS = ["-m", MODEL, "-ngl", "99", "-fa", "1",
             "-ctk", "q8_0", "-ctv", "q8_0",
             "-p", "0", "-n", "128", "-d", "0", "-r", "5",
             "-o", "json"]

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
    """PASS: RAM free > 8 GB, shared < 400 MB, dedicated < 2500 MB,
    no llama processes (=> LM Studio empty)."""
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

def clean_env(extra):
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("GGML_VK") or k.startswith("GGML_CUDA"):
            del env[k]
    env.update(extra)
    return env

def run_bench(label, env_extra):
    env = clean_env(env_extra)
    cmd = [BENCH] + BASE_ARGS
    log(f"RUN {label}: env_extra={env_extra}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, env=env)
    max_shr = [0.0]
    stop = threading.Event()
    def sampler():
        while not stop.is_set():
            try:
                _, shr = gpu_mem()
                if shr > max_shr[0]:
                    max_shr[0] = shr
            except Exception:
                pass
            stop.wait(5)
    th = threading.Thread(target=sampler, daemon=True)
    th.start()
    try:
        out, err = proc.communicate(timeout=1200)
    except subprocess.TimeoutExpired:
        proc.kill()
        out, err = proc.communicate()
        stop.set()
        log(f"RUN {label}: TIMEOUT")
        return {"label": label, "ok": False, "reason": "timeout",
                "max_shr_mb": max_shr[0]}
    stop.set()
    rc = proc.returncode
    res = {"label": label, "ok": False, "rc": rc,
           "max_shr_mb": round(max_shr[0], 1), "env": env_extra}
    if rc != 0:
        res["reason"] = f"rc={rc}"
        res["tail"] = (out + err)[-800:]
        log(f"RUN {label}: FAIL rc={rc} tail={(out + err)[-300:]}")
        return res
    if max_shr[0] > 1000:
        res["reason"] = f"shared spill {max_shr[0]:.0f} MB"
        log(f"RUN {label}: DISCARD spill shared={max_shr[0]:.0f} MB")
        return res
    try:
        rows = json.loads(out[out.index("["):])
    except Exception as e:
        res["reason"] = f"parse: {e}"
        res["tail"] = out[-800:]
        log(f"RUN {label}: PARSE FAIL {e} tail={out[-300:]}")
        return res
    tg = None
    for row in rows:
        if row.get("n_prompt") == 0 and row.get("n_gen") == 128:
            tg = row
    if tg is None:
        res["reason"] = f"no tg128 row in {len(rows)} rows"
        res["tail"] = out[-800:]
        return res
    res.update({"ok": True,
                "tg128_avg": tg.get("avg_ts"),
                "tg128_std": tg.get("stddev_ts"),
                "samples": tg.get("samples_ts")})
    log(f"RUN {label}: OK tg128={tg.get('avg_ts')} "
        f"+/- {tg.get('stddev_ts')} samples={tg.get('samples_ts')} "
        f"max_shr={max_shr[0]:.0f} MB")
    return res

def arm(label, env_extra):
    """Gate, run, rerun once behind a fresh gate if invalid."""
    r = {"label": label, "ok": False, "reason": "gate never passed",
         "env": env_extra}
    for attempt in (1, 2):
        ok, info = wait_gate(f"{label}#{attempt}")
        if not ok:
            log(f"ARM {label}: gate never passed (attempt {attempt})")
            continue
        r = run_bench(label, env_extra)
        r["gate"] = info
        r["attempt"] = attempt
        if r["ok"]:
            return r
        log(f"ARM {label}: invalid ({r.get('reason')}), "
            f"{'rerunning' if attempt == 1 else 'giving up'}")
        time.sleep(20)
    return r

def run_perf():
    """One perf-logger run, fusion OFF. tg128, -r 1.
    Prints the logger's per-op lines verbatim (bounded)."""
    label = "perf_fusion_off"
    ok, info = wait_gate(label)
    if not ok:
        log("PERF: gate never passed, skipping")
        return {"label": label, "ok": False, "reason": "gate"}
    env = clean_env({"GGML_VK_DISABLE_FUSION": "1",
                     "GGML_VK_PERF_LOGGER": "1"})
    args = ["-m", MODEL, "-ngl", "99", "-fa", "1",
            "-ctk", "q8_0", "-ctv", "q8_0",
            "-p", "0", "-n", "128", "-d", "0", "-r", "1"]
    log(f"RUN {label}: env GGML_VK_DISABLE_FUSION=1 "
        f"GGML_VK_PERF_LOGGER=1, -r 1")
    try:
        r = subprocess.run([BENCH] + args, capture_output=True,
                           text=True, env=env, timeout=1200)
    except subprocess.TimeoutExpired:
        log("PERF: TIMEOUT")
        return {"label": label, "ok": False, "reason": "timeout"}
    combined = (r.stdout or "") + "\n" + (r.stderr or "")
    log(f"PERF rc={r.returncode}")
    perf_lines = [ln for ln in combined.splitlines()
                  if "perf" in ln.lower()]
    log(f"PERF lines found: {len(perf_lines)}")
    for ln in perf_lines[-140:]:
        log("PERF| " + ln.strip())
    # tg line from the text table, if present
    for ln in combined.splitlines():
        if re.search(r"\|\s*tg128\s*\|", ln):
            log("PERF| " + ln.strip())
    return {"label": label, "ok": r.returncode == 0,
            "n_perf_lines": len(perf_lines), "gate": info}

results = []
log("=== N3 FUSION START ===")
log("bench:", BENCH, "exists:", os.path.exists(BENCH))
log("model:", MODEL, "exists:", os.path.exists(MODEL))

a = arm("A_default", {})
results.append(a)
b = arm("B_fusion_off", {"GGML_VK_DISABLE_FUSION": "1"})
results.append(b)
p = run_perf()
results.append(p)

log("=== DELTA ===")
if a.get("ok") and b.get("ok"):
    av, bv = a["tg128_avg"], b["tg128_avg"]
    delta_pct = (bv - av) / av * 100.0
    cost_pct = (av - bv) / av * 100.0
    log(f"A default tg128 = {av} +/- {a['tg128_std']}")
    log(f"B fusion-off tg128 = {bv} +/- {b['tg128_std']}")
    log(f"fusion-off delta = {delta_pct:+.2f}% "
        f"(cost of disabling fusion = {cost_pct:.2f}%)")
else:
    log(f"delta not computable: A ok={a.get('ok')} B ok={b.get('ok')}")

log("=== FINAL GATE ===")
wait_gate("final", max_s=120)
log("===SUMMARY===")
print(json.dumps(results, indent=1), flush=True)
log("===END SUMMARY===")
log("N3 FUSION DONE")
