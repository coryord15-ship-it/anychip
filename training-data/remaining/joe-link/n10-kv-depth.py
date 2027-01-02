# n10-kv-depth.py -- N10: f16 vs q8_0 KV depth sweep rerun on the
# official Vulkan b12843 build (overnight sweep was the fork build).
# One fresh llama-bench process per (config, depth):
#   -p 512 -n 128 -d <depth> -r 5 -fa 1 -ngl 99 -ctk X -ctv X
# GPU dedicated/shared sampled during every run; spill trip line
# 1500 MB shared (same as overnight). ASCII only.
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BENCH = r"D:\YourProject\moe-arm2\vulkan-official\b12843\llama-bench.exe"
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LM = "http://127.0.0.1:1298"
SPILL_MB = 1500.0
DEPTHS = (0, 8192, 16384, 32768)
CONFIGS = (("f16", "f16", "f16"), ("q8_0", "q8_0", "q8_0"))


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


def lm_loaded():
    try:
        req = urllib.request.Request(LM + "/api/v0/models")
        with urllib.request.urlopen(req, timeout=15) as r:
            data = json.loads(r.read().decode())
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
    except Exception as e:
        return f"ERR {e!r}"


def gate(tag):
    try:
        ram = free_ram_gb()
        ded, shr = gpu_mem()
        procs = llama_procs()
        loaded = lm_loaded()
    except Exception as e:
        log(f"GATE {tag}: ERROR {e}")
        return False, {}
    ok = (ram > 8.0 and shr < 400 and ded < 2500 and not procs
          and loaded == [])
    info = {"ram_free_gb": ram, "ded_mb": ded, "shr_mb": shr,
            "llama_procs": procs, "lm_loaded": loaded}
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


def run_bench(cfg_name, ctk, ctv, depth):
    label = f"{cfg_name} d{depth}"
    cmd = [BENCH, "-m", MODEL, "-ngl", "99", "-fa", "1",
           "-ctk", ctk, "-ctv", ctv,
           "-p", "512", "-n", "128", "-d", str(depth), "-r", "5",
           "-o", "json"]
    log(f"RUN {label}: {' '.join(cmd[1:])}")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    peak = {"ded": 0.0, "shr": 0.0}
    stop = threading.Event()

    def sampler():
        while not stop.is_set():
            try:
                ded, shr = gpu_mem()
                peak["ded"] = max(peak["ded"], ded)
                peak["shr"] = max(peak["shr"], shr)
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
        log(f"RUN {label}: TIMEOUT")
        return {"cfg": cfg_name, "depth": depth, "ok": False,
                "reason": "timeout",
                "peak_shr_mb": round(peak["shr"], 1),
                "peak_ded_mb": round(peak["ded"], 1)}
    stop.set()
    rc = proc.returncode
    res = {"cfg": cfg_name, "depth": depth, "ok": False, "rc": rc,
           "peak_shr_mb": round(peak["shr"], 1),
           "peak_ded_mb": round(peak["ded"], 1),
           "spill": peak["shr"] > SPILL_MB}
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
    pp = tg = None
    for row in rows:
        if row.get("n_depth", depth) != depth:
            continue
        if row.get("n_prompt") == 512 and row.get("n_gen") == 0:
            pp = row
        if row.get("n_gen") == 128 and row.get("n_prompt") == 0:
            tg = row
    if tg is None:
        res["reason"] = "no tg row"
        res["tail"] = out[-600:]
        log(f"RUN {label}: NO TG ROW tail={out[-300:]}")
        return res
    res.update({"ok": True,
                "tg128": tg.get("avg_ts"),
                "tg128_std": tg.get("stddev_ts"),
                "pp512": pp.get("avg_ts") if pp else None,
                "pp512_std": pp.get("stddev_ts") if pp else None})
    log(f"RUN {label}: tg128={res['tg128']} +/-{res['tg128_std']} "
        f"pp512={res['pp512']} peak_shr={peak['shr']:.0f} MB "
        f"peak_ded={peak['ded']:.0f} MB spill={res['spill']}")
    return res


def arm(cfg_name, ctk, ctv, depth):
    r = {"cfg": cfg_name, "depth": depth, "ok": False,
         "reason": "gate never passed"}
    for attempt in (1, 2):
        ok, info = wait_gate(f"{cfg_name}-d{depth}#{attempt}")
        if not ok:
            continue
        r = run_bench(cfg_name, ctk, ctv, depth)
        r["gate"] = info
        r["attempt"] = attempt
        if r["ok"]:
            return r
        log(f"ARM {cfg_name} d{depth}: invalid ({r.get('reason')}), "
            f"{'rerunning' if attempt == 1 else 'giving up'}")
        time.sleep(20)
    return r


results = []
log("=== N10 KV DEPTH RERUN START ===")
log("bench exists:", os.path.exists(BENCH))
log("model exists:", os.path.exists(MODEL))

ok, info = wait_gate("session", max_s=600)
log("SESSION GATE:", ok, info)
if ok:
    for cfg_name, ctk, ctv in CONFIGS:
        for depth in DEPTHS:
            results.append(arm(cfg_name, ctk, ctv, depth))
else:
    log("SESSION GATE NEVER PASSED -- no runs")

log("=== FINAL GATE ===")
wait_gate("final", max_s=120)
log("===SUMMARY===")
print(json.dumps(results, indent=1), flush=True)
log("===END SUMMARY===")
log("N10 KV DEPTH DONE")
