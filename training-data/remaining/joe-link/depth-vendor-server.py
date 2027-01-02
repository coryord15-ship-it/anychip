import json, os, subprocess, sys, threading, time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
BACKEND = os.path.join(
    USER, ".lmstudio", "extensions", "backends",
    "llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0")
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
SERVER = os.path.join(BACKEND, "llama-server.exe")
MODEL = (r"~\.lmstudio\models\unsloth"
         r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
         r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
TMP = os.environ.get("TEMP", r"C:\\Windows\\Temp")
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
        return False
    ok = ram > 8.0 and shr < 400 and ded < 2500 and not procs
    log(f"GATE {tag}: {'PASS' if ok else 'FAIL'} ram={ram} "
        f"ded={ded} shr={shr} procs={procs}")
    return ok

def http(path, payload=None, timeout=30):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode()
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8", "replace"))

results = {"engine": "lmstudio-vendor-rocm-2.83.0", "arms": []}
log("=== VENDOR SERVER DEPTH START ===")
log("server exists:", os.path.exists(SERVER))

if not gate("vendor-pre"):
    results["note"] = "pre-gate never passed"
    print(json.dumps(results, indent=1), flush=True)
    log("VENDOR SERVER DEPTH DONE (no run)")
    sys.exit(0)

env = dict(os.environ)
env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN + os.pathsep
               + env.get("PATH", ""))
args = [SERVER, "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "-c", "40000", "-t", "12", "-np", "1",
        "-ngl", "99", "-fa", "1", "-ctk", "q8_0", "-ctv", "q8_0"]
log("launch:", " ".join(args))
logpath = os.path.join(TMP, "depth-vendor-server.log")
proc = None
try:
    lf = open(logpath, "w")
    proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                            env=env, cwd=BACKEND)
    log("server pid:", proc.pid)
    deadline = time.time() + 300
    healthy = False
    while time.time() < deadline:
        if proc.poll() is not None:
            log("SERVER EXITED EARLY rc:", proc.returncode)
            break
        try:
            http("/health", timeout=5)
            healthy = True
            break
        except Exception:
            time.sleep(4)
    if not healthy:
        results["note"] = "server not healthy within 300s"
        try:
            with open(logpath) as f:
                results["log_tail"] = f.read()[-1500:]
        except Exception:
            pass
    else:
        log("healthy; RAM free GB:", free_ram_gb())
        base_text = (
            "def quicksort(arr):\n    if len(arr) <= 1:\n"
            "        return arr\n    pivot = arr[len(arr) // 2]\n"
            "    left = [x for x in arr if x < pivot]\n"
            "    middle = [x for x in arr if x == pivot]\n"
            "    right = [x for x in arr if x > pivot]\n"
            "    return quicksort(left) + middle + quicksort(right)\n\n"
            "# The function above sorts a list using the quicksort "
            "algorithm, choosing the middle element as the pivot and "
            "partitioning the remaining elements into three groups.\n\n")
        tok = http("/tokenize", {"content": base_text * 4}, timeout=60)
        ids = tok["tokens"]
        log("base token chunk:", len(ids))
        big = []
        while len(big) < 16384 + 16:
            big.extend(ids)
        for depth in (8192, 16384):
            prompt_ids = big[:depth]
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
                    stop.wait(4)
            th = threading.Thread(target=sampler, daemon=True)
            th.start()
            arm_res = {"depth": depth}
            try:
                t0 = time.time()
                resp = http("/completion",
                            {"prompt": prompt_ids, "n_predict": 128,
                             "temperature": 0, "cache_prompt": False},
                            timeout=900)
                arm_res["wall_s"] = round(time.time() - t0, 1)
                tm = resp.get("timings", {})
                arm_res["prompt_n"] = tm.get("prompt_n")
                arm_res["prompt_per_second"] = tm.get("prompt_per_second")
                arm_res["predicted_n"] = tm.get("predicted_n")
                arm_res["predicted_per_second"] = tm.get(
                    "predicted_per_second")
                arm_res["ok"] = True
            except Exception as e:
                arm_res["ok"] = False
                arm_res["reason"] = str(e)[:300]
            stop.set()
            arm_res["max_shr_mb"] = round(max_shr[0], 1)
            arm_res["spilled"] = max_shr[0] > SPILL_MB
            log(f"ARM vendor d{depth}: {arm_res}")
            results["arms"].append(arm_res)
finally:
    if proc is not None and proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=30)
        except Exception:
            subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                           capture_output=True, timeout=60)
    time.sleep(5)
    log("post-kill llama procs:", llama_procs())

gate("vendor-final")
log("===SUMMARY===")
print(json.dumps(results, indent=1), flush=True)
log("===END SUMMARY===")
log("VENDOR SERVER DEPTH DONE")
