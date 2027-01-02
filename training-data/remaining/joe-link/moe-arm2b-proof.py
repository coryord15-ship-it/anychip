# moe-arm2b-proof.py -- Arm 2B step 1: prove the adrianhoehne
# fork's llama-server on gpt-oss-20B (small MoE) BEFORE the
# 30B is touched. Cory approved running the fork binaries
# Nov 28, 2026 ("Run the fork -- get the real hotness
# table"). Checks: LM Studio empty (OOM guard), fork server
# health within a hard deadline, one short completion, and
# that --moe-layer-perf-out actually writes a JSON file.
# Server tree killed in finally. ASCII only.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
WORK = r"D:\YourProject\moe-arm2"
FORK_DIR = os.path.join(WORK, "fork")
FORK_SERVER = os.path.join(FORK_DIR, "llama-server.exe")
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
MODEL = os.path.join(
    USER, ".lmstudio", "models", "lmstudio-community",
    "gpt-oss-20b-GGUF", "gpt-oss-20b-MXFP4.gguf")
PERF_OUT = os.path.join(WORK, "perf-gptoss-proof.json")
PORT = 18101
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")
LOG = os.path.join(TMP, "moe-arm2b-fork-proof-server.log")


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


def kill_tree(pid):
    try:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, text=True, timeout=30)
        print(f"  tree killed (pid {pid})", flush=True)
    except Exception as e:
        print("  kill failed:", repr(e), flush=True)


def log_tail(path, keys, cap=40):
    try:
        with open(path, "r", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as e:
        print("  (log unreadable:", e, ")", flush=True)
        return
    print(f"  --- server log tail ({len(lines)} lines) ---",
          flush=True)
    for line in lines[-25:]:
        print("  LOG: " + line[:240], flush=True)
    if keys:
        print("  --- keyed lines ---", flush=True)
        n = 0
        for line in lines:
            low = line.lower()
            if any(k in low for k in keys):
                print("  KEY: " + line[:240], flush=True)
                n += 1
                if n >= cap:
                    break


print("=== OOM guard: LM Studio state ===", flush=True)
try:
    loaded = lm_loaded()
    print("LM loaded:", loaded if loaded else "(none)", flush=True)
    if loaded:
        print("ABORT: LM Studio not empty.", flush=True)
        sys.exit(0)
except Exception as e:
    print("LM check failed:", repr(e), "-- aborting.", flush=True)
    sys.exit(0)

if os.path.exists(PERF_OUT):
    os.remove(PERF_OUT)

env = dict(os.environ)
env["PATH"] = (FORK_DIR + os.pathsep + VENDOR_BIN + os.pathsep
               + env.get("PATH", ""))
args = [FORK_SERVER,
        "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "-c", "4096", "-ngl", "99", "-t", "12",
        "--moe-layer-perf-out", PERF_OUT]
print("launch:", " ".join(args), flush=True)
proc = None
try:
    lf = open(LOG, "w")
    proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                            env=env, cwd=FORK_DIR)
    print("server pid:", proc.pid, flush=True)
    deadline = time.time() + 300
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
    if not healthy:
        print("NOT HEALTHY within 300s (hang suspected)",
              flush=True)
        log_tail(LOG, ("error", "failed", "vulkan", "device",
                       "alloc", "moe"))
        sys.exit(0)
    print(f"healthy after load; one short completion", flush=True)
    t0 = time.time()
    r = http(BASE, "/v1/chat/completions",
             {"messages": [{"role": "user",
                            "content": "Write a Python function "
                                       "that reverses a string."}],
              "max_tokens": 48, "temperature": 0},
             timeout=600)
    dt = time.time() - t0
    out_tok = r.get("usage", {}).get("completion_tokens", 0)
    print(f"completion: {out_tok} tok in {dt:.1f}s "
          f"= {out_tok / dt if dt else 0:.2f} tok/s", flush=True)
    time.sleep(2)  # let the perf file flush after the request
    if os.path.exists(PERF_OUT):
        sz = os.path.getsize(PERF_OUT)
        print(f"PERF FILE WRITTEN: {PERF_OUT} ({sz} bytes)",
              flush=True)
        with open(PERF_OUT, "r", errors="replace") as f:
            head = f.read(3000)
        print("PERF HEAD:", head, flush=True)
    else:
        print("PERF FILE MISSING after completed request",
              flush=True)
    log_tail(LOG, ("vulkan", "device", "offload", "moe",
                   "expert", "error"))
finally:
    if proc is not None:
        kill_tree(proc.pid)
    time.sleep(5)
print("ARM2B PROOF DONE", flush=True)
