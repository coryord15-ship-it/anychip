# n2-mmvq.py -- Bob's test N2: MMVQ toggles on decode.
# Three arms on official Vulkan b12843 llama-bench, Q3_K_XL,
# protocol mirrored exactly from knob-sweep.py (same bench args,
# same gate, same spill-discard and one-rerun rule):
#   1. baseline      (no env)
#   2. disable_mmvq  GGML_VK_DISABLE_MMVQ=1
#   3. force_mmvq    GGML_VK_FORCE_MMVQ=1
# Bob's keep line: only beyond +/-1% vs same-session baseline.
# ASCII only.
import json, os, subprocess, sys, threading, time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BENCH = r"D:\YourProject\moe-arm2\vulkan-official\b12843\llama-bench.exe"
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
BASE_ARGS = ["-m", MODEL, "-ngl", "99", "-fa", "1",
             "-ctk", "q8_0", "-ctv", "q8_0",
             "-p", "512,4096", "-n", "128", "-d", "0", "-r", "5",
             "-o", "json"]
LM = "http://127.0.0.1:1298"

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

def lm_loaded():
    """Model ids LM Studio reports as loaded; [] if API unreachable
    (server down = nothing loaded)."""
    try:
        req = urllib.request.Request(LM + "/api/v0/models")
        with urllib.request.urlopen(req, timeout=10) as r:
            data = json.loads(r.read().decode("utf-8", "replace"))
    except Exception:
        return []
    found = []
    def walk(node):
        if isinstance(node, dict):
            if node.get("state") == "loaded" and "id" in node:
                found.append(node["id"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(data)
    return found

def gate(tag):
    """PASS: RAM>8GB, shared<400MB, ded<2500MB, no llama procs, LM empty."""
    try:
        ram = free_ram_gb()
        ded, shr = gpu_mem()
        procs = llama_procs()
        lm = lm_loaded()
    except Exception as e:
        log(f"GATE {tag}: ERROR {e}")
        return False, {}
    ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs and not lm
    info = {"ram_free_gb": ram, "ded_mb": ded, "shr_mb": shr,
            "llama_procs": procs, "lm_loaded": lm}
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

def run_bench(label, env_extra):
    """One bench arm with mid-run shared-memory sampling."""
    env = dict(os.environ)
    for k in list(env):
        if k.startswith("GGML_VK") or k.startswith("GGML_CUDA"):
            del env[k]
    env.update(env_extra)
    cmd = [BENCH] + BASE_ARGS
    log(f"RUN {label}: env={env_extra}")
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

def arm(label, env_extra):
    """Gate, run, and rerun once behind a fresh gate if invalid."""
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

results = []
log("=== N2 MMVQ START ===")
log("bench:", BENCH, "exists:", os.path.exists(BENCH))
log("model:", MODEL, "exists:", os.path.exists(MODEL))

ARMS = [
    ("baseline", {}),
    ("disable_mmvq", {"GGML_VK_DISABLE_MMVQ": "1"}),
    ("force_mmvq", {"GGML_VK_FORCE_MMVQ": "1"}),
]
by_label = {}
for label, env in ARMS:
    r = arm(label, env)
    results.append(r)
    by_label[label] = r

base = by_label.get("baseline", {})
if base.get("ok"):
    btg, bpp = base["tg128"][0], base["pp4096"][0]
    for label, _env in ARMS[1:]:
        r = by_label[label]
        if r.get("ok"):
            dtg = (r["tg128"][0] / btg - 1.0) * 100.0
            dpp = (r["pp4096"][0] / bpp - 1.0) * 100.0
            r["delta_tg128_pct"] = round(dtg, 2)
            r["delta_pp4096_pct"] = round(dpp, 2)
            log(f"DELTA {label}: tg128 {dtg:+.2f}%  pp4096 {dpp:+.2f}% "
                f"(keep line: beyond +/-1%)")

log("=== FINAL GATE ===")
wait_gate("final", max_s=120)
log("===SUMMARY===")
print(json.dumps(results, indent=1), flush=True)
log("===END SUMMARY===")
log("N2 MMVQ DONE")
