# settings-diff-vram.py -- meter dedicated/shared GPU
# memory for the MATCH42 standalone config (Step 1
# follow-up): launch, wait healthy, sample Windows GPU
# counters, kill tree. Also samples the idle baseline
# first. ASCII only.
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
MODEL = os.path.join(
    USER, ".lmstudio", "models", "lmstudio-community",
    "Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")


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

    walk(http(LM, "/api/v0/models", timeout=15))
    return found


def gpu_mem():
    """Return (dedicated_MB, shared_MB) summed over GPU
    adapter instances, or None on failure."""
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage').CounterSamples | Measure-Object"
             " -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples | Measure-Object "
             "-Property CookedValue -Sum; "
             "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
            capture_output=True, text=True, timeout=60)
        parts = (r.stdout or "").strip().replace(",", "").split()
        if len(parts) >= 2:
            return float(parts[0]), float(parts[1])
        print("  counter raw:", (r.stdout or "")[:200],
              (r.stderr or "")[:200], flush=True)
    except Exception as e:
        print("  counter ERR", repr(e), flush=True)
    return None


print("=== guard: LM empty ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)", flush=True)
if loaded:
    print("ABORT.", flush=True)
    sys.exit(0)

base = gpu_mem()
print("GPU idle baseline (dedicated MB, shared MB):", base,
      flush=True)

logpath = os.path.join(TMP, "settings-diff-vram.log")
env = dict(os.environ)
env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN + os.pathsep
               + env.get("PATH", ""))
args = [os.path.join(BACKEND, "llama-server.exe"),
        "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "-c", "16384", "-t", "12", "-np", "1", "-ngl", "42"]
print("launch:", " ".join(args), flush=True)
proc = None
try:
    lf = open(logpath, "w")
    proc = subprocess.Popen(args, stdout=lf,
                            stderr=subprocess.STDOUT,
                            env=env, cwd=BACKEND)
    deadline = time.time() + 420
    healthy = False
    while time.time() < deadline:
        if proc.poll() is not None:
            print("SERVER EXITED EARLY, rc:", proc.returncode,
                  flush=True)
            break
        try:
            http(BASE, "/health", timeout=5)
            healthy = True
            break
        except Exception:
            time.sleep(4)
    print("healthy:", healthy, flush=True)
    if healthy:
        # one short generation so KV/buffers are exercised
        r = http(BASE, "/v1/chat/completions",
                 {"messages": [{"role": "user",
                                "content": "Say OK."}],
                  "max_tokens": 16, "temperature": 0},
                 timeout=300)
        print("gen ok, timings:", r.get("timings"), flush=True)
        for i in range(3):
            print(f"GPU loaded sample {i}:", gpu_mem(),
                  flush=True)
            time.sleep(2)
finally:
    if proc is not None:
        subprocess.run(["taskkill", "/PID", str(proc.pid),
                        "/T", "/F"], capture_output=True,
                       text=True, timeout=30)
        print("tree killed", flush=True)
    time.sleep(5)
print("GPU after kill:", gpu_mem(), flush=True)
print("VRAM METER DONE", flush=True)
