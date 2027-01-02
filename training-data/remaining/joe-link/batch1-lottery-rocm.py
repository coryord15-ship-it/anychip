# batch1-lottery-rocm.py -- Batch 1 item 2b (Bob #7):
# spawn lottery / noise floor, ROCm side.
# 8 FRESH vendor-server starts (LM Studio ROCm backend
# 2.83.0, vendor bin on PATH -- the proven standalone
# route). Each start serves ONE fixed battery prompt
# (code, temp 0, 300 tokens); timing from the server
# response timings block. The scored generation is the
# first generation of each fresh process -- process
# start state is the thing being measured.
# Clean-machine gate before every start; a start whose
# shared GPU memory trips the line is discarded + redone.
# LM Studio stays a bystander, verified empty. ASCII only.
import json
import os
import subprocess
import sys
import time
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
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")
TRIP_SHARED_MB = 1500.0

PROMPT = ("Write a Python function that implements a "
          "binary search tree with insert, delete, and "
          "in-order traversal. Include docstrings and "
          "example usage.")


def http(base, path, payload=None, timeout=30):
    url = base + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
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

    walk(http(LM, "/api/v0/models"))
    return found


def ram_free_gb():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    try:
        return float((r.stdout or "0").strip().replace(",", ""))
    except ValueError:
        return -1.0


def gpu_mem():
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
            capture_output=True, text=True, timeout=45)
        parts = (r.stdout or "").strip().replace(",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


def gate(tag):
    ok = True
    loaded = lm_loaded()
    ram = ram_free_gb()
    gpu = gpu_mem()
    print(f"  GATE[{tag}]: LM loaded: "
          f"{loaded if loaded else '(none)'}; RAM free "
          f"{ram:.1f} GB; GPU (ded, shared MB): {gpu}",
          flush=True)
    if loaded or ram <= 8.0 or gpu is None \
            or gpu[1] > 400.0 or gpu[0] > 2500.0:
        ok = False
    print(f"  GATE[{tag}]: {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


def gate_wait(tag, tries=5):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(20)
    return False


def one_start(idx, attempt):
    logpath = os.path.join(
        TMP, f"lottery-rocm-{idx}-{attempt}.log")
    env = dict(os.environ)
    env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN
                   + os.pathsep + env.get("PATH", ""))
    args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
            "--port", str(PORT), "-c", "16384", "-t", "12",
            "-np", "1", "-ngl", "99", "-fa", "1",
            "-ctk", "q8_0", "-ctv", "q8_0"]
    if attempt == 1 and idx == 1:
        print("server cmd:", " ".join(args), flush=True)
    proc = None
    val = None
    try:
        lf = open(logpath, "w")
        proc = subprocess.Popen(args, stdout=lf,
                                stderr=subprocess.STDOUT,
                                env=env, cwd=BACKEND)
        deadline = time.time() + 420
        healthy = False
        while time.time() < deadline:
            if proc.poll() is not None:
                print("  SERVER EXITED EARLY, rc:",
                      proc.returncode, flush=True)
                break
            try:
                http(BASE, "/health", timeout=5)
                healthy = True
                break
            except Exception:
                time.sleep(4)
        if not healthy:
            print("  NOT HEALTHY within 420s", flush=True)
            return None
        g = gpu_mem()
        print(f"  start {idx}.{attempt}: healthy; GPU "
              f"loaded {g}; RAM free {ram_free_gb():.1f}",
              flush=True)
        r = http(BASE, "/v1/chat/completions",
                 {"messages": [{"role": "user",
                                "content": PROMPT}],
                  "max_tokens": 300, "temperature": 0},
                 timeout=1200)
        tm = r.get("timings", {}) or {}
        val = tm.get("predicted_per_second", 0.0) or None
        print(f"  start {idx}.{attempt}: decode "
              f"{val} tok/s (predicted_n="
              f"{tm.get('predicted_n')}, prompt "
              f"{tm.get('prompt_per_second')} tok/s)",
              flush=True)
        g = gpu_mem()
        if g is not None and g[1] > TRIP_SHARED_MB:
            print(f"  start {idx}.{attempt}: SHARED TRIP "
                  f"{g} -- DISCARDED", flush=True)
            return None
        return val
    finally:
        if proc is not None:
            subprocess.run(["taskkill", "/PID", str(proc.pid),
                            "/T", "/F"], capture_output=True,
                           text=True, timeout=30)
        time.sleep(8)


means = []
for idx in range(1, 9):
    if not gate_wait(f"rocm-start{idx}-pre"):
        print(f"  start {idx}: GATE NEVER PASSED",
              flush=True)
        means.append(None)
        continue
    val = None
    for attempt in (1, 2):
        val = one_start(idx, attempt)
        if val is not None:
            break
        print(f"  start {idx} attempt {attempt} discarded; "
              "redo", flush=True)
        time.sleep(15)
    means.append(val)

good = [m for m in means if m is not None]
print("=== 8 fresh-process decode means (ROCm vendor "
      "server, first generation each) ===", flush=True)
for i, m in enumerate(means, 1):
    print(f"  start {i}: {m}", flush=True)
if good:
    lo, hi = min(good), max(good)
    avg = sum(good) / len(good)
    print(f"  n={len(good)} min={lo:.2f} max={hi:.2f} "
          f"mean={avg:.2f} spread={hi - lo:.2f} "
          f"({(hi - lo) / avg * 100:.1f}% of mean)",
          flush=True)
print("final: LM loaded:", lm_loaded() or "(none)",
      flush=True)
print("final GPU:", gpu_mem(), "RAM free:",
      ram_free_gb(), flush=True)
print("BATCH1-LOTTERY-ROCM DONE", flush=True)
