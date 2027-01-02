# batch1-envvar2.py -- recovery + completion of
# batch1-envvar (Bob #1). The first run crashed on an
# HTTP 400 from the JIT load call (error body never
# captured) BEFORE its restore step, leaving the
# env-var LM Studio instance running, empty. This run:
#  1. Prints the /api/v0/models entries verbatim to
#     learn the Q3's exact identifier.
#  2. Retries the JIT load with full error-body
#     capture (the still-running instance HAS
#     ROCBLAS_USE_HIPBLASLT=0 in its environment --
#     it was launched by the crashed job).
#  3. Runs the ~3,652-token prefill prompt x2, scrapes
#     the LM server log delta (snapshot taken NOW,
#     before the load, so the engine-start lines --
#     incl. any TensileLibrary error -- are in it).
#  4. Restores: close LM Studio, relaunch NORMALLY,
#     verify running empty. ASCII only.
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
        raise RuntimeError(f"HTTP {e.code} on {path}: "
                           f"{body[:800]}")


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
              f"{(r.stdout or r.stderr or '').strip()[:160]}",
              flush=True)
    for i in range(12):
        if not api_up():
            break
        time.sleep(5)
    time.sleep(4)
    print("  API up after kill:", api_up(), flush=True)


def launch_normal():
    p = subprocess.Popen([LMS_EXE, "--run-as-service"],
                         creationflags=DETACHED, close_fds=True)
    print(f"  launched LM Studio (normal) pid {p.pid}",
          flush=True)
    for i in range(36):
        if api_up():
            print(f"  API up after ~{(i + 1) * 5}s",
                  flush=True)
            return True
        time.sleep(5)
    return False


print("=== state on entry ===", flush=True)
print("API up:", api_up(), flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)

mid = None
prefill_rates = []
error_seen = None
try:
    if api_up():
        print("LM loaded:", lm_loaded() or "(none)",
              flush=True)
        data = http("/api/v0/models")
        print("=== /api/v0/models entries (compact) ===",
              flush=True)

        def show(node, depth=0):
            global mid
            if isinstance(node, dict):
                keys = {k: node[k] for k in
                        ("id", "object", "type", "state",
                         "publisher", "path", "display_name")
                        if k in node}
                if keys.get("id"):
                    print("  ENTRY:", json.dumps(keys)[:300],
                          flush=True)
                    blob = json.dumps(node).lower()
                    if "q3" in blob and "30b" in blob:
                        mid = node["id"]
                for v in node.values():
                    show(v, depth + 1)
            elif isinstance(node, list):
                for v in node:
                    show(v, depth + 1)

        show(data)
        print("chosen Q3 id:", mid, flush=True)
except Exception as e:
    print("models inspection failed:", repr(e), flush=True)

snap = log_snapshot()
print("log snapshot sizes:", {os.path.basename(k): v
      for k, v in snap.items()
      if v > 0 and "2026-11-29" in k or "2026-11-28" in k},
      flush=True)

if mid and api_up() and not lm_loaded():
    for attempt in (1, 2, 3):
        try:
            t0 = time.time()
            http("/v1/chat/completions",
                 {"model": mid,
                  "messages": [{"role": "user",
                                "content": "Say OK."}],
                  "max_tokens": 4, "temperature": 0},
                 timeout=1200)
            print(f"JIT load OK on attempt {attempt}: "
                  f"{time.time() - t0:.1f}s", flush=True)
            break
        except Exception as e:
            print(f"JIT load attempt {attempt} failed: "
                  f"{e}", flush=True)
            time.sleep(20)
    print("loaded now:", lm_loaded(), flush=True)
    print("GPU loaded:", gpu_mem(), "RAM free:",
          ram_free_gb(), flush=True)
    if lm_loaded():
        for i in (1, 2):
            t0 = time.time()
            r = http("/v1/chat/completions",
                     {"model": mid,
                      "messages": [{"role": "user",
                                    "content": LONG_PROMPT}],
                      "max_tokens": 16, "temperature": 0},
                     timeout=1200)
            print(f"long prompt {i}: wall "
                  f"{time.time() - t0:.1f}s usage="
                  f"{r.get('usage', {})}", flush=True)
            time.sleep(2)
        time.sleep(3)
        delta = log_delta(snap)
        print("\n=== LM server log delta (env-var run) ===",
              flush=True)
        pe_full = re.findall(r"prompt eval time.*", delta)
        for ln in pe_full:
            print("  TIME:", ln.strip()[:220], flush=True)
        prefill_rates = [float(x) for x in re.findall(
            r"prompt eval time\s*=.*?(\d+\.?\d*)\s*tokens "
            r"per second", delta)]
        ev_full = re.findall(r"eval time.*", delta)
        for ln in ev_full[-4:]:
            print("  TIME:", ln.strip()[:220], flush=True)
        tens = [ln for ln in delta.splitlines()
                if "tensile" in ln.lower()
                or "rocblaslt" in ln.lower()]
        print(f"  tensile/rocblaslt lines: {len(tens)}",
              flush=True)
        for ln in tens[:10]:
            print("  TENS:", ln.strip()[:220], flush=True)
        error_seen = any("cannot read" in ln.lower()
                         or "could not load" in ln.lower()
                         for ln in tens)
        off = [ln for ln in delta.splitlines()
               if "offload" in ln.lower()
               or "n_gpu_layers" in ln.lower()
               or "gpu layers" in ln.lower()]
        for ln in off[:6]:
            print("  OFFL:", ln.strip()[:220], flush=True)
else:
    print("SKIP TEST: mid/load state not as required "
          f"(mid={mid})", flush=True)

print("\n=== restore: close, relaunch NORMAL ===", flush=True)
kill_lm()
ok2 = launch_normal()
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
print("  baseline to beat: 3991.9", flush=True)
print(f"  TensileLibrary error in env-var run log: "
      f"{error_seen}", flush=True)
print("BATCH1-ENVVAR2 DONE", flush=True)
