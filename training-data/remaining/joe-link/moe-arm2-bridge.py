# moe-arm2-bridge.py -- bridge control: standalone vendor
# server with an Arm-1-equivalent plain layer split
# (-ngl 34 of 49, no -ot, no cache), same battery x2.
# Separates "standalone engine path" from "placement".
# Then scrapes all three server logs for buffer totals and
# moe-cache stats. ASCII only.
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

PROMPTS = [
    ("code",
     "Write a Python function that implements a binary search tree "
     "with insert, delete, and in-order traversal. Include "
     "docstrings and example usage."),
    ("math",
     "Prove that the sum of the first n odd numbers equals n "
     "squared, then compute the sum of the first 500 odd numbers "
     "step by step."),
    ("story",
     "Write the opening of a fantasy story about a lighthouse "
     "keeper who finds a door in the sea caves below the "
     "lighthouse."),
    ("chat",
     "Explain how to change a bicycle tire, then give tips for "
     "avoiding flat tires in the future."),
]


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


print("=== OOM guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)", flush=True)
if loaded:
    print("ABORT.", flush=True)
    sys.exit(0)

logpath = os.path.join(TMP, "moe-arm2-bridge-server.log")
env = dict(os.environ)
env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN + os.pathsep
               + env.get("PATH", ""))
args = [os.path.join(BACKEND, "llama-server.exe"),
        "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "-c", "16384", "-ngl", "34", "-t", "12"]
print("launch:", " ".join(args), flush=True)
proc = None
try:
    lf = open(logpath, "w")
    proc = subprocess.Popen(args, stdout=lf,
                            stderr=subprocess.STDOUT,
                            env=env, cwd=BACKEND)
    print("server pid:", proc.pid, flush=True)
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
    if healthy:
        for p in (1, 2):
            rows = []
            for name, prompt in PROMPTS:
                t0 = time.time()
                r = http(BASE, "/v1/chat/completions",
                         {"messages": [{"role": "user",
                                        "content": prompt}],
                          "max_tokens": 300, "temperature": 0},
                         timeout=1200)
                dt = time.time() - t0
                out_tok = r.get("usage", {}).get(
                    "completion_tokens", 0)
                tps = out_tok / dt if dt > 0 else 0
                rows.append((name, out_tok, dt, tps))
                print(f"  pass{p} {name}: {out_tok} tok in "
                      f"{dt:.1f}s = {tps:.2f} tok/s", flush=True)
            mean = sum(x[3] for x in rows) / len(rows)
            print(f"  pass{p} MEAN: {mean:.2f} tok/s", flush=True)
    else:
        print("NOT HEALTHY within 420s", flush=True)
finally:
    if proc is not None:
        kill_tree(proc.pid)
    time.sleep(5)

print("\n=== log scrape: buffer totals + moe cache ===", flush=True)
for name in ("moe-arm2-cache-server.log",
             "moe-arm2-split-server.log",
             "moe-arm2-bridge-server.log"):
    path = os.path.join(TMP, name)
    print(f"--- {name} ---", flush=True)
    if not os.path.isfile(path):
        print("  (missing)", flush=True)
        continue
    with open(path, "r", errors="replace") as f:
        lines = f.read().splitlines()
    rocm = [l for l in lines if "ROCm0 model buffer" in l]
    for l in rocm[:3]:
        print("  " + l[:200], flush=True)
    for l in lines:
        low = l.lower()
        if "offloaded" in low or "kv self size" in low:
            print("  " + l[:200], flush=True)
    moe = [l for l in lines
           if "moe" in l.lower() and "load_tensors" not in l]
    seen = set()
    for l in moe:
        key = l[20:60]
        if key in seen:
            continue
        seen.add(key)
        print("  MOE: " + l[:220], flush=True)
        if len(seen) > 25:
            break
print("BRIDGE DONE", flush=True)
