# batch1-envvar3.py -- diagnose the LM Studio JIT load
# failure seen in batch1-envvar/2 (Bob #1 test).
#  1. Scrape the LM Studio server logs for the failed
#     load sections (engine error output).
#  2. CONTROL: JIT-load the Q3 in the CURRENT, normally
#     launched LM Studio instance (no env var). If the
#     control loads, the env var is the difference;
#     if it fails too, LM Studio cannot JIT-load this
#     file regardless -- scrape that failure too.
#  3. If the control load works, ALSO send the long
#     prefill prompt once -- that gives the through-LM
#     baseline in the normal instance for the report.
#  4. Restore: close + relaunch normal, verify empty.
# ASCII only.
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
                           f"{body[:600]}")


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


def scrape_log(max_bytes=600000, tag=""):
    """Print interesting lines from the tail of the
    newest server logs."""
    files = sorted(glob.glob(os.path.join(LOGDIR, "*.log")),
                   key=lambda p: os.path.getmtime(p))
    print(f"--- log scrape {tag}: "
          f"{[os.path.basename(f) for f in files[-2:]]} ---",
          flush=True)
    keys = ("error", "fail", "rocblas", "hipblaslt",
            "tensile", "exit", "crash", "abort",
            "could not", "cannot", "invalid")
    shown = 0
    for p in files[-2:]:
        try:
            size = os.path.getsize(p)
            with open(p, "r", errors="replace") as f:
                f.seek(max(0, size - max_bytes))
                text = f.read()
        except OSError as e:
            print("  read failed:", p, repr(e), flush=True)
            continue
        lines = text.splitlines()
        # print the LAST 60 interesting lines
        hits = [ln for ln in lines
                if any(k in ln.lower() for k in keys)]
        for ln in hits[-60:]:
            print("  LOG:", ln.strip()[:240], flush=True)
            shown += 1
    print(f"  ({shown} lines shown)", flush=True)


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


print("=== scrape: why did the env-var loads fail? ===",
      flush=True)
scrape_log(tag="env-var failures")

print("\n=== control: JIT load in NORMAL instance ===",
      flush=True)
print("API up:", api_up(), "loaded:",
      lm_loaded() or "(none)", flush=True)
control_ok = False
if api_up() and not lm_loaded():
    try:
        t0 = time.time()
        http("/v1/chat/completions",
             {"model": MID,
              "messages": [{"role": "user",
                            "content": "Say OK."}],
              "max_tokens": 4, "temperature": 0},
             timeout=1200)
        control_ok = True
        print(f"CONTROL LOAD OK: {time.time() - t0:.1f}s",
              flush=True)
    except Exception as e:
        print("CONTROL LOAD FAILED:", e, flush=True)
    print("loaded now:", lm_loaded(), flush=True)
    print("GPU:", gpu_mem(), "RAM free:", ram_free_gb(),
          flush=True)
    if control_ok:
        for i in (1, 2):
            t0 = time.time()
            r = http("/v1/chat/completions",
                     {"model": MID,
                      "messages": [{"role": "user",
                                    "content": LONG_PROMPT}],
                      "max_tokens": 16, "temperature": 0},
                     timeout=1200)
            print(f"control long prompt {i}: wall "
                  f"{time.time() - t0:.1f}s usage="
                  f"{r.get('usage', {})}", flush=True)
            time.sleep(2)
        time.sleep(3)
        scrape_log(max_bytes=300000,
                   tag="control run timing/error lines")
print("control_ok:", control_ok, flush=True)

print("\n=== restore: close, relaunch NORMAL ===", flush=True)
kill_lm()
if launch_normal():
    print("LM loaded (must be none):",
          lm_loaded() or "(none)", flush=True)
print("final GPU:", gpu_mem(), "RAM free:", ram_free_gb(),
      flush=True)
print("BATCH1-ENVVAR3 DONE", flush=True)
