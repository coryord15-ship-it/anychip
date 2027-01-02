import json, os, subprocess, sys, threading, time

BENCH = r"D:\YourProject\moe-arm2\vulkan-official\b12843\llama-bench.exe"
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
BASE_ARGS = ["-m", MODEL, "-ngl", "99", "-fa", "1",
             "-ctk", "q8_0", "-ctv", "q8_0",
             "-p", "512,4096", "-n", "128", "-d", "0", "-r", "5",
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
    hits = [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in out]
    return hits

def gate(tag):
    """Returns (ok, info). PASS: RAM>8GB, shared<400MB, ded<2500MB, no llama procs."""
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

def run_bench(label, env_extra, extra_args):
    """One bench arm with mid-run shared-memory sampling. Returns dict or None."""
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("GGML_VK") or k.startswith("GGML_CUDA"):
            del env[k]
    env.update(env_extra)
    cmd = [BENCH] + BASE_ARGS + extra_args
    log(f"RUN {label}: env={env_extra} extra={extra_args}")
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
           "max_shr_mb": round(max_shr[0], 1), "env": env_extra,
           "extra": extra_args}
    if rc != 0:
        res["reason"] = f"rc={rc}"
        res["tail"] = out[-800:]
        log(f"RUN {label}: FAIL rc={rc} tail={out[-300:]}")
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
    vals = {}
    for row in rows:
        np_, ng = row.get("n_prompt"), row.get("n_gen")
        if ng == 0 and np_ == 512:
            vals["pp512"] = (row.get("avg_ts"), row.get("stddev_ts"))
        elif ng == 0 and np_ == 4096:
            vals["pp4096"] = (row.get("avg_ts"), row.get("stddev_ts"))
        elif np_ == 0 and ng == 128:
            vals["tg128"] = (row.get("avg_ts"), row.get("stddev_ts"))
    if not all(k in vals for k in ("pp512", "pp4096", "tg128")):
        res["reason"] = f"missing rows {list(vals)}"
        res["tail"] = out[-800:]
        return res
    res.update({"ok": True, "pp512": vals["pp512"],
                "pp4096": vals["pp4096"], "tg128": vals["tg128"]})
    log(f"RUN {label}: OK pp512={vals['pp512']} pp4096={vals['pp4096']} "
        f"tg128={vals['tg128']} max_shr={max_shr[0]:.0f} MB")
    return res

def arm(label, env_extra, extra_args):
    """Gate, run, and rerun once behind a fresh gate if invalid."""
    r = {"label": label, "ok": False, "reason": "gate never passed",
         "env": env_extra, "extra": extra_args}
    for attempt in (1, 2):
        ok, info = wait_gate(f"{label}#{attempt}")
        if not ok:
            log(f"ARM {label}: gate never passed (attempt {attempt})")
            continue
        r = run_bench(label, env_extra, extra_args)
        r["gate"] = info
        r["attempt"] = attempt
        if r["ok"]:
            return r
        log(f"ARM {label}: invalid ({r.get('reason')}), "
            f"{'rerunning' if attempt == 1 else 'giving up'}")
        time.sleep(20)
    return r

results = []
log("=== KNOB SWEEP START ===")
log("bench:", BENCH, "exists:", os.path.exists(BENCH))
log("model:", MODEL, "exists:", os.path.exists(MODEL))

KNOBS = [
    ("baseline", {}),
    ("disable_coopmat", {"GGML_VK_DISABLE_COOPMAT": "1"}),
    ("disable_f16", {"GGML_VK_DISABLE_F16": "1"}),
    ("disable_stream_k", {"GGML_VK_DISABLE_STREAM_K": "1"}),
    ("force_mmq", {"GGML_VK_FORCE_MMQ": "1"}),
]
by_label = {}
for label, env in KNOBS:
    r = arm(label, env, [])
    results.append(r)
    by_label[label] = r

base = by_label.get("baseline", {})
winners = []
if base.get("ok"):
    btg, bpp = base["tg128"][0], base["pp4096"][0]
    for label, env in KNOBS[1:]:
        r = by_label[label]
        if r.get("ok") and (r["tg128"][0] > btg * 1.01 or
                            r["pp4096"][0] > bpp * 1.01):
            winners.append((label, env))
    log(f"WINNERS (>+1% on tg128 or pp4096): {[w[0] for w in winners]}")

final_env = {}
if len(winners) >= 2:
    import itertools
    for (l1, e1), (l2, e2) in itertools.combinations(winners, 2):
        env = dict(e1); env.update(e2)
        r = arm(f"combo_{l1}+{l2}", env, [])
        results.append(r)
        by_label[r["label"]] = r
    # final env = env of the best combo by tg128, else best single winner
    combos = [r for r in results if r["label"].startswith("combo_") and r["ok"]]
    if combos:
        best = max(combos, key=lambda r: r["tg128"][0])
        final_env = best["env"]
    else:
        best = max((by_label[l] for l, _ in winners),
                   key=lambda r: r["tg128"][0])
        final_env = best["env"]
elif len(winners) == 1:
    final_env = winners[0][1]
log(f"FINAL ENV for ubatch arms: {final_env}")

log("=== UBATCH ARMS ===")
for ub in (512, 1024, 2048):
    r = arm(f"ub{ub}", final_env, ["-ub", str(ub)])
    results.append(r)

log("=== FINAL GATE ===")
wait_gate("final", max_s=120)
log("===SUMMARY===")
print(json.dumps(results, indent=1), flush=True)
log("===END SUMMARY===")
log("KNOB SWEEP DONE")
