# batch1-envvar5.py -- Batch 1 item 4, final form
# (Bob #1: ROCBLAS_USE_HIPBLASLT=0).
# Prerequisite fix (documented deviation): LM Studio
# has NO per-model config for the Q3 and its defaults
# cannot load it (log proof in batch1-envvar3: user
# ngl 42 fit-abort + a 20992 MiB KV allocation on a
# 16 GB card -- identical with/without the env var).
# Create the Q3 concrete config mirroring tonight's
# Q4 config shape: contextLength 16384, threads 12,
# offloadRatio 1.0 (the 13.8 GB file fits whole --
# proven by every standalone run), 1 session, no
# keep-in-memory. Reversible: delete the file.
# Then a clean A/B through LM Studio itself:
#   CONTROL: normal instance, JIT load, long prompt x2
#   ENV:     relaunch with ROCBLAS_USE_HIPBLASLT=0,
#            JIT load, long prompt x2
# Metric: server-log "prompt eval time" tok/s on the
# ~3,652-token steam-engine prompt; plus whether the
# TensileLibrary error lines appear in each arm's log.
# Restore at the end: LM Studio relaunched NORMALLY,
# running empty. ASCII only.
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
LMS_EXE = r"C:\Program Files\LM Studio\LM Studio.exe"
LM = "http://127.0.0.1:1298"
LOGDIR = os.path.join(USER, ".lmstudio", "server-logs",
                      "2026-11")
DETACHED = 0x00000008 | 0x00000200
MID = "unsloth/qwen3-coder-30b-a3b-instruct"
CFG_DIR = os.path.join(
    USER, ".lmstudio", ".internal",
    "user-concrete-model-default-config", "unsloth",
    "Qwen3-Coder-30B-A3B-Instruct-GGUF")
CFG = os.path.join(
    CFG_DIR,
    "Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf.json")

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
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        body = ""
        try:
            body = e.read().decode(errors="replace")
        except Exception:
            pass
        raise RuntimeError(f"HTTP {e.code}: {body[:500]}")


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
              f"{(r.stdout or r.stderr or '').strip()[:140]}",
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
            print(f"  API up after ~{(i + 1) * 5}s",
                  flush=True)
            return True
        time.sleep(5)
    print("  API never came up", flush=True)
    return False


def run_arm(tag):
    """Assumes LM Studio is up and empty. JIT-loads the
    Q3, runs the long prompt x2, scrapes the log delta.
    Returns dict with prefill rates + error flag."""
    print(f"--- ARM {tag} ---", flush=True)
    loaded = lm_loaded()
    print("  loaded at arm start:",
          loaded if loaded else "(none)", flush=True)
    if loaded:
        return {"tag": tag, "error": "not empty"}
    snap = log_snapshot()
    out = {"tag": tag, "prefill": [], "tensile_error": None}
    try:
        t0 = time.time()
        http("/v1/chat/completions",
             {"model": MID,
              "messages": [{"role": "user",
                            "content": "Say OK."}],
              "max_tokens": 4, "temperature": 0},
             timeout=1200)
        print(f"  JIT load OK: {time.time() - t0:.1f}s",
              flush=True)
    except Exception as e:
        print("  JIT LOAD FAILED:", e, flush=True)
        out["error"] = str(e)
        return out
    print("  loaded now:", lm_loaded(), flush=True)
    print("  GPU loaded:", gpu_mem(), "RAM free:",
          ram_free_gb(), flush=True)
    for i in (1, 2):
        t0 = time.time()
        r = http("/v1/chat/completions",
                 {"model": MID,
                  "messages": [{"role": "user",
                                "content": LONG_PROMPT}],
                  "max_tokens": 16, "temperature": 0},
                 timeout=1200)
        print(f"  long prompt {i}: wall "
              f"{time.time() - t0:.1f}s usage="
              f"{r.get('usage', {})}", flush=True)
        time.sleep(2)
    time.sleep(3)
    delta = log_delta(snap)
    pe = re.findall(r"prompt eval time.*", delta)
    for ln in pe:
        print("  TIME:", ln.strip()[:220], flush=True)
    out["prefill"] = [float(x) for x in re.findall(
        r"prompt eval time\s*=.*?(\d+\.?\d*)\s*tokens "
        r"per second", delta)]
    tens = [ln for ln in delta.splitlines()
            if "tensile" in ln.lower()
            or "rocblaslt" in ln.lower()]
    print(f"  tensile/rocblaslt lines: {len(tens)}",
          flush=True)
    for ln in tens[:8]:
        print("  TENS:", ln.strip()[:220], flush=True)
    out["tensile_error"] = any(
        "cannot read" in ln.lower()
        or "could not load" in ln.lower() for ln in tens)
    off = [ln for ln in delta.splitlines()
           if "offload" in ln.lower()
           or "n_gpu_layers" in ln.lower()
           or "fit_params" in ln.lower()]
    for ln in off[:6]:
        print("  OFFL:", ln.strip()[:220], flush=True)
    return out


print("=== create Q3 concrete config (if absent) ===",
      flush=True)
if os.path.exists(CFG):
    print("  exists already:", CFG, flush=True)
    with open(CFG, errors="replace") as f:
        print(f.read()[:1500], flush=True)
else:
    os.makedirs(CFG_DIR, exist_ok=True)
    cfg = {
        "preset": "",
        "operation": {"fields": []},
        "load": {
            "fields": [
                {"key": "llm.load.contextLength",
                 "value": 16384},
                {"key": "llm.load.llama.cpuThreadPoolSize",
                 "value": 12},
                {"key": "llm.load.llama.acceleration."
                        "offloadRatio", "value": 1.0},
                {"key": "llm.load.numParallelSessions",
                 "value": 1},
                {"key": "llm.load.llama.keepModelInMemory",
                 "value": False},
            ]
        },
    }
    with open(CFG, "w") as f:
        json.dump(cfg, f, indent=2)
    print("  created:", CFG, flush=True)

print("\n=== fresh normal instance for CONTROL ===",
      flush=True)
kill_lm()
launch_lm(None, "normal-control")
control = run_arm("CONTROL (no env var)")

print("\n=== relaunch with ROCBLAS_USE_HIPBLASLT=0 ===",
      flush=True)
kill_lm()
launch_lm({"ROCBLAS_USE_HIPBLASLT": "0"}, "env-var")
env_arm = run_arm("ENV (ROCBLAS_USE_HIPBLASLT=0)")

print("\n=== restore: relaunch NORMAL ===", flush=True)
kill_lm()
launch_lm(None, "normal-final")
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
for arm in (control, env_arm):
    print(f"  {arm['tag']}: prefill={arm.get('prefill')} "
          f"tensile_error={arm.get('tensile_error')} "
          f"error={arm.get('error')}", flush=True)
print("  standalone baseline on record: 3991.9 tok/s",
      flush=True)
print("BATCH1-ENVVAR5 DONE", flush=True)
