# batch1-envvar.py -- Batch 1 item 4 (Bob #1):
# ROCBLAS_USE_HIPBLASLT=0 in LM Studio's environment.
# Fully close LM Studio (process tree), relaunch it
# with the env var set, JIT-load the Q3 (nothing
# preloaded first -- verified), send the ~3,652-token
# prefill prompt from the rocBLASLt hunt (steam-engine
# passage x55), and read LM Studio's own server log
# for: prompt-eval tok/s (server-reported) and whether
#   rocblaslt error: Cannot read "TensileLibrary_lazy_gfx1201.dat"
# still appears. Baseline to beat: 3,991.9 tok/s
# (standalone vendor server, clean machine, error in
# log). THEN close LM Studio and relaunch it NORMALLY
# (no env var), left running empty -- setup as found.
# ASCII only.
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
LMS_EXE = r"C:\Program Files\LM Studio\LM Studio.exe"
LM = "http://127.0.0.1:1298"
LOGDIR = os.path.join(USER, ".lmstudio", "server-logs",
                      "2026-11")
DETACHED = 0x00000008 | 0x00000200

PARA = ("The history of the steam engine stretches from "
        "the aeolipile of Hero of Alexandria through the "
        "atmospheric engines of Newcomen and the separate "
        "condenser of James Watt, whose improvements in "
        "efficiency turned a mine pump into the prime mover "
        "of the industrial revolution, driving factories, "
        "locomotives and steamships across the nineteenth "
        "century world. ")
LONG_PROMPT = ("Read the following passage carefully and "
               "then summarise it in one sentence.\n\n"
               + PARA * 55 + "\nSummary:")


def http(path, payload=None, timeout=30):
    url = LM + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def api_up():
    try:
        http("/v1/models", timeout=5)
        return True
    except Exception:
        return False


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


def q3_model_id():
    """Find the catalog id of the UD-Q3_K_XL entry."""
    try:
        data = http("/api/v0/models")
    except Exception as e:
        print("  models list failed:", repr(e), flush=True)
        return None
    hits = []

    def walk(node, path=""):
        if isinstance(node, dict):
            blob = json.dumps(node)
            if "UD-Q3_K_XL" in blob or "ud-q3_k_xl" in blob.lower():
                if "id" in node:
                    hits.append(node["id"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(data)
    print("  Q3 id candidates:", hits, flush=True)
    return hits[0] if hits else None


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


def log_snapshot():
    snap = {}
    for p in glob.glob(os.path.join(LOGDIR, "*.log")):
        try:
            snap[p] = os.path.getsize(p)
        except OSError:
            pass
    return snap


def log_delta(snap):
    out = []
    for p in sorted(glob.glob(os.path.join(LOGDIR, "*.log"))):
        off = snap.get(p, 0)
        try:
            with open(p, "r", errors="replace") as f:
                f.seek(off)
                out.append(f.read())
        except OSError as e:
            out.append(f"(read failed {p}: {e})")
    return "\n".join(out)


def kill_lm():
    for image in ("LM Studio.exe", "llama-server.exe"):
        r = subprocess.run(["taskkill", "/F", "/T", "/IM",
                            image], capture_output=True,
                           text=True, timeout=30)
        print(f"  taskkill {image}: "
              f"{(r.stdout or r.stderr or '').strip()[:160]}",
              flush=True)
    for i in range(12):
        if not api_up():
            break
        time.sleep(5)
    time.sleep(4)
    print("  API up after kill:", api_up(), flush=True)


def launch_lm(env_extra, tag):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    p = subprocess.Popen([LMS_EXE, "--run-as-service"],
                         creationflags=DETACHED, close_fds=True,
                         env=env)
    print(f"  launched LM Studio ({tag}) pid {p.pid}",
          flush=True)
    for i in range(36):
        if api_up():
            print(f"  API up after ~{(i + 1) * 5}s", flush=True)
            return True
        time.sleep(5)
    print("  API never came up", flush=True)
    return False


print("=== pre-state ===", flush=True)
print("API up:", api_up(), flush=True)
if api_up():
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)
print("log dir files:", [os.path.basename(p) for p in
      sorted(glob.glob(os.path.join(LOGDIR, "*.log")))],
      flush=True)

print("\n=== close LM Studio fully ===", flush=True)
kill_lm()
g = gpu_mem()
print("GPU after kill:", g, "RAM free:", ram_free_gb(),
      flush=True)

snap = log_snapshot()
print("log snapshot:", {os.path.basename(k): v
      for k, v in snap.items()}, flush=True)

print("\n=== relaunch with ROCBLAS_USE_HIPBLASLT=0 ===",
      flush=True)
ok = launch_lm({"ROCBLAS_USE_HIPBLASLT": "0"}, "env-var")
prefill_rates = []
error_seen = None
if ok:
    loaded = lm_loaded()
    print("LM loaded after relaunch:",
          loaded if loaded else "(none)", flush=True)
    if loaded:
        print("ABORT TEST: something preloaded -- Cory's "
              "rule. Skipping load; restoring normal LM.",
              flush=True)
    else:
        mid = q3_model_id() or \
            "unsloth/qwen3-coder-30b-a3b-instruct"
        print("JIT model id:", mid, flush=True)
        t0 = time.time()
        http("/v1/chat/completions",
             {"model": mid,
              "messages": [{"role": "user",
                            "content": "Say OK."}],
              "max_tokens": 4, "temperature": 0},
             timeout=1200)
        print(f"JIT load + first tokens: "
              f"{time.time() - t0:.1f}s", flush=True)
        print("loaded now:", lm_loaded(), flush=True)
        print("GPU loaded:", gpu_mem(), "RAM free:",
              ram_free_gb(), flush=True)
        for i in (1, 2):
            t0 = time.time()
            r = http("/v1/chat/completions",
                     {"model": mid,
                      "messages": [{"role": "user",
                                    "content": LONG_PROMPT}],
                      "max_tokens": 16, "temperature": 0},
                     timeout=1200)
            wall = time.time() - t0
            u = r.get("usage", {})
            print(f"long prompt {i}: wall {wall:.1f}s "
                  f"usage={u}", flush=True)
            time.sleep(2)
        time.sleep(3)
        delta = log_delta(snap)
        print("\n=== LM server log delta (env-var run) ===",
              flush=True)
        pe = re.findall(
            r"prompt eval time\s*=.*?(\d+\.?\d*)\s*tokens "
            r"per second", delta)
        pe_full = re.findall(r"prompt eval time.*", delta)
        for ln in pe_full:
            print("  TIME:", ln.strip()[:220], flush=True)
        prefill_rates = [float(x) for x in pe]
        tens = [ln for ln in delta.splitlines()
                if "tensile" in ln.lower()
                or "rocblaslt" in ln.lower()]
        print(f"  tensile/rocblaslt lines in delta: "
              f"{len(tens)}", flush=True)
        for ln in tens[:10]:
            print("  TENS:", ln.strip()[:220], flush=True)
        error_seen = any("cannot read" in ln.lower()
                         or "could not load" in ln.lower()
                         for ln in tens)
        off = [ln for ln in delta.splitlines()
               if "offload" in ln.lower()
               or "n_gpu_layers" in ln.lower()]
        for ln in off[:6]:
            print("  OFFL:", ln.strip()[:220], flush=True)

print("\n=== restore: close, relaunch NORMAL ===", flush=True)
kill_lm()
ok2 = launch_lm(None, "normal")
if ok2:
    print("LM loaded (must be none):",
          lm_loaded() or "(none)", flush=True)

print("\n=== final state ===", flush=True)
r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-Process llama-server -ErrorAction "
     "SilentlyContinue | ForEach-Object { $_.Id }"],
    capture_output=True, text=True, timeout=60)
print("standalone llama-server processes:",
      (r.stdout or "").strip() or "(none)", flush=True)
print("API up:", api_up(), flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)
print("=== SUMMARY ===", flush=True)
print(f"  env-var prefill rates (log, tok/s): "
      f"{prefill_rates}", flush=True)
print(f"  baseline to beat: 3991.9", flush=True)
print(f"  TensileLibrary error in env-var run log: "
      f"{error_seen}", flush=True)
print("BATCH1-ENVVAR DONE", flush=True)
