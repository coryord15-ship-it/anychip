# t2-speed-pinned.py -- Bob batch #17, T2: speed
# recheck with the 9070 XT pinned via --device.
# T1 found: Vulkan0 = RX 9070 XT, Vulkan1 = iGPU.
# Arm A (pinned): llama-bench -m Q3 --device
#   Vulkan0 -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0
#   -p 4096 -n 128 -r 5 -o json, fresh process.
#   PASS: tg128 within 1% of 201 (198.99..203.01),
#   pp4096 within 1% of 4059 (4018.41..4099.59).
# Arm B (unpinned): same, no --device; record
#   which device it picks from stderr + speed.
#   Safety: RAM watchdog (kill if free RAM
#   < 3.5 GB) and a 420 s cap -- if auto lands
#   on the iGPU this arm could crawl/thrash.
# Gate: hard = LM empty, RAM free > 8 GB, no
# llama procs; GPU figures recorded (baseline
# shifted with the iGPU on: 892/97 aggregate).
# ASCII only.
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
BENCH = os.path.join(VK, "llama-bench.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LM = "http://127.0.0.1:1298"
DEVICE = "Vulkan0"
TG_LO, TG_HI = 201 * 0.99, 201 * 1.01
PP_LO, PP_HI = 4059 * 0.99, 4059 * 1.01


def http(path, timeout=15):
    req = urllib.request.Request(LM + path)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def lm_loaded():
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

    walk(http("/api/v0/models"))
    return found


def ps(cmd, timeout=60):
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        cmd], capture_output=True, text=True,
                       timeout=timeout)
    return (r.stdout or "").strip()


def ram_free_gb():
    out = ps("(Get-CimInstance Win32_OperatingSystem) | "
             "ForEach-Object { '{0:N1}' -f "
             "($_.FreePhysicalMemory/1MB) }")
    try:
        return float(out.splitlines()[-1].replace(",", ""))
    except Exception:
        return -1.0


def gpu_mem():
    try:
        out = ps("$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
                 "Dedicated Usage').CounterSamples | "
                 "Measure-Object -Property CookedValue -Sum; "
                 "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
                 "Shared Usage').CounterSamples | "
                 "Measure-Object -Property CookedValue -Sum; "
                 "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)",
                 timeout=45)
        parts = out.replace(",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


def llama_procs():
    r = subprocess.run(["tasklist"], capture_output=True,
                       text=True, timeout=60)
    low = (r.stdout or "").lower()
    return [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in low]


def gate(tag):
    try:
        loaded = lm_loaded()
    except Exception as e:
        loaded = f"ERR {e!r}"
    ram = ram_free_gb()
    gpu = gpu_mem()
    procs = llama_procs()
    ok = (loaded == [] and ram > 8.0 and not procs
          and gpu is not None and gpu[1] <= 1500.0
          and gpu[0] <= 3000.0)
    print(f"  GATE[{tag}]: LM loaded: {loaded}; RAM free "
          f"{ram:.1f} GB; GPU agg (ded, shr MB): {gpu}; "
          f"procs: {procs or '(none)'} -> "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def gate_wait(tag, tries=8):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(20)
    return False


def device_lines(text, limit=25):
    hits = []
    for ln in text.splitlines():
        low = ln.lower()
        if "vulkan" in low or "device" in low:
            hits.append(ln.strip()[:200])
    return hits[:limit]


def run_bench(label, extra, timeout_s, ram_watch=False):
    cmd = [BENCH, "-m", Q3] + extra + [
        "-ngl", "99", "-fa", "1", "-ctk", "q8_0",
        "-ctv", "q8_0", "-p", "4096", "-n", "128",
        "-r", "5", "-o", "json"]
    print(f"RUN {label}: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)
    state = {"killed": None, "peak_shr": 0.0}
    stop = threading.Event()

    def watcher():
        while not stop.is_set():
            try:
                g = gpu_mem()
                if g and g[1] > state["peak_shr"]:
                    state["peak_shr"] = g[1]
                if ram_watch and ram_free_gb() < 3.5:
                    state["killed"] = "free RAM < 3.5 GB"
                    subprocess.run(
                        ["taskkill", "/PID", str(proc.pid),
                         "/T", "/F"], capture_output=True,
                        text=True, timeout=30)
                    return
            except Exception:
                pass
            stop.wait(3)

    th = threading.Thread(target=watcher, daemon=True)
    th.start()
    try:
        out, err = proc.communicate(timeout=timeout_s)
        timed_out = False
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/PID", str(proc.pid),
                        "/T", "/F"], capture_output=True,
                       text=True, timeout=30)
        out, err = proc.communicate()
        timed_out = True
    stop.set()
    res = {"label": label, "rc": proc.returncode,
           "timed_out": timed_out,
           "watchdog": state["killed"],
           "peak_shr_mb": round(state["peak_shr"], 1),
           "device_lines": device_lines(err or "")}
    print(f"  {label}: rc={res['rc']} timeout={timed_out} "
          f"watchdog={state['killed']} peak_shr="
          f"{res['peak_shr_mb']} MB", flush=True)
    for ln in res["device_lines"]:
        print(f"    dev| {ln}", flush=True)
    if timed_out or state["killed"]:
        res["ok"] = False
        res["reason"] = ("timeout" if timed_out
                         else f"watchdog: {state['killed']}")
        res["stderr_tail"] = (err or "")[-600:]
        return res
    try:
        rows = json.loads(out[out.index("["):])
    except Exception as e:
        res.update({"ok": False, "reason": f"parse: {e}",
                    "tail": (out or "")[-600:]})
        return res
    for row in rows:
        np_, ng = row.get("n_prompt"), row.get("n_gen")
        if ng == 0 and np_ == 4096:
            res["pp4096"] = (row.get("avg_ts"),
                             row.get("stddev_ts"))
        elif np_ == 0 and ng == 128:
            res["tg128"] = (row.get("avg_ts"),
                            row.get("stddev_ts"))
    res["ok"] = ("pp4096" in res and "tg128" in res)
    if res["ok"]:
        print(f"  {label}: pp4096={res['pp4096']} "
              f"tg128={res['tg128']}", flush=True)
    else:
        res["reason"] = "missing rows"
        res["tail"] = (out or "")[-600:]
    return res


RESULTS = {}

# sanity: device mapping still as T1 found it
out, _ = (lambda r: ((r.stdout or "") + (r.stderr or ""),
                     r.returncode))(
    subprocess.run([BENCH, "--list-devices"],
                   capture_output=True, text=True, timeout=120))
mapping_ok = ("Vulkan0: AMD Radeon RX 9070 XT" in out
              and "Vulkan1: AMD Radeon(TM) Graphics" in out)
print(f"device mapping recheck (Vulkan0=9070XT, "
      f"Vulkan1=iGPU): {mapping_ok}", flush=True)

if not mapping_ok:
    print("ABORT: device mapping changed since T1", flush=True)
else:
    if gate_wait("A-pre"):
        RESULTS["pinned"] = run_bench(
            "pinned", ["--device", DEVICE], 900)
    else:
        print("ARM A: GATE NEVER PASSED", flush=True)
    time.sleep(10)
    if gate_wait("B-pre"):
        RESULTS["unpinned"] = run_bench(
            "unpinned", [], 420, ram_watch=True)
    else:
        print("ARM B: GATE NEVER PASSED", flush=True)

print("\n=== VERDICTS ===", flush=True)
p = RESULTS.get("pinned") or {}
if p.get("ok"):
    tg, pp = p["tg128"][0], p["pp4096"][0]
    tg_ok = TG_LO <= tg <= TG_HI
    pp_ok = PP_LO <= pp <= PP_HI
    print(f"T2 PINNED: tg128 {tg:.2f} in "
          f"[{TG_LO:.2f}, {TG_HI:.2f}] -> "
          f"{'PASS' if tg_ok else 'FAIL'}; pp4096 {pp:.2f} "
          f"in [{PP_LO:.2f}, {PP_HI:.2f}] -> "
          f"{'PASS' if pp_ok else 'FAIL'}; T2 overall: "
          f"{'PASS' if (tg_ok and pp_ok) else 'FAIL'}",
          flush=True)
else:
    print(f"T2 PINNED: NO RESULT {p.get('reason')}",
          flush=True)
u = RESULTS.get("unpinned") or {}
if u.get("ok"):
    print(f"T2 UNPINNED: pp4096={u['pp4096']} "
          f"tg128={u['tg128']} peak_shr={u['peak_shr_mb']}",
          flush=True)
else:
    print(f"T2 UNPINNED: NO RESULT {u.get('reason')}",
          flush=True)

print("\n=== final state ===", flush=True)
print("llama procs:", llama_procs() or "(none)", flush=True)
try:
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU agg (ded, shr MB):", gpu_mem(), flush=True)
print("SUMMARY_JSON:", json.dumps(RESULTS), flush=True)
print("T2 SPEED PINNED DONE", flush=True)
