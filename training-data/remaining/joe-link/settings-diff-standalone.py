# settings-diff-standalone.py -- STEP 1b: restart LM Studio
# (unloads the 30B; verify empty), then run the standalone
# ROCm llama-server with the settings LM Studio provably
# used (from its server log): n_gpu_layers 42 (offloadRatio
# 0.85 as found on disk), threads 12, ctx 16384, 1 slot.
# All other knobs at this build's defaults; the standalone
# log states them for the side-by-side. Battery x3 timed by
# the server's own response timings. Then a BRIDGE34
# reference (-ngl 34, Arm 2's bridge config) battery x2.
# ASCII only.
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


def ram_free():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


def kill_tree(pid):
    try:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, text=True, timeout=30)
        print(f"  tree killed (pid {pid})", flush=True)
    except Exception as e:
        print("  kill failed:", repr(e), flush=True)


print("=== restart LM Studio (unload 30B) ===", flush=True)
for image in ("LM Studio.exe",):
    r = subprocess.run(["taskkill", "/F", "/T", "/IM", image],
                       capture_output=True, text=True, timeout=30)
    print(f"  {image}: {(r.stdout or r.stderr or '').strip()}",
          flush=True)
time.sleep(4)
DETACHED = 0x00000008 | 0x00000200
p = subprocess.Popen(
    [r"C:\Program Files\LM Studio\LM Studio.exe",
     "--run-as-service"],
    creationflags=DETACHED, close_fds=True)
print(f"  relaunched pid {p.pid}", flush=True)
up = False
for i in range(24):
    time.sleep(5)
    try:
        req = urllib.request.Request(LM + "/v1/models")
        with urllib.request.urlopen(req, timeout=5) as r:
            if r.status == 200:
                up = True
                break
    except Exception:
        pass
print("  LM API up:", up, flush=True)
loaded = lm_loaded()
print("  LM loaded:", loaded if loaded else "(none)", flush=True)
if loaded:
    print("ABORT: LM Studio not empty after restart.", flush=True)
    sys.exit(0)
print("  RAM free (GB):", ram_free(), flush=True)


def scrape_init(logpath):
    keys = ("llama_context:", "llama_kv_cache", "offloaded",
            "model buffer", "compute buffer", "kv self",
            "flash_attn", "n_batch", "n_ubatch", "type_k",
            "type_v", "mmap", "n_threads", "graph split",
            "load_tensors", "buffer size", "n_ctx", "n_seq")
    try:
        with open(logpath, "r", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as e:
        print("  (log unreadable:", e, ")", flush=True)
        return
    seen = set()
    n = 0
    for line in lines:
        low = line.lower()
        if any(k.lower() in low for k in keys):
            s = line.strip()[:230]
            if s in seen:
                continue
            seen.add(s)
            print("  INIT: " + s, flush=True)
            n += 1
            if n >= 80:
                print("  INIT: ... (cap)", flush=True)
                break


def run_config(label, extra_args, logname, passes):
    print(f"\n########## {label} ##########", flush=True)
    logpath = os.path.join(TMP, logname)
    env = dict(os.environ)
    env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN + os.pathsep
                   + env.get("PATH", ""))
    args = [os.path.join(BACKEND, "llama-server.exe"),
            "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
            "-c", "16384", "-t", "12", "-np", "1"] + extra_args
    print("launch:", " ".join(args), flush=True)
    proc = None
    all_rows = []
    try:
        lf = open(logpath, "w")
        proc = subprocess.Popen(
            args, stdout=lf, stderr=subprocess.STDOUT,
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
        if not healthy:
            print("NOT HEALTHY within 420s", flush=True)
            scrape_init(logpath)
            return None
        print("healthy; RAM free (GB):", ram_free(), flush=True)
        for p in range(1, passes + 1):
            rows = []
            for name, prompt in PROMPTS:
                t0 = time.time()
                r = http(BASE, "/v1/chat/completions",
                         {"messages": [{"role": "user",
                                        "content": prompt}],
                          "max_tokens": 300, "temperature": 0},
                         timeout=1200)
                wall = time.time() - t0
                tm = r.get("timings", {}) or {}
                pps = tm.get("predicted_per_second", 0.0)
                pn = tm.get("predicted_n", 0)
                pp = tm.get("prompt_per_second", 0.0)
                rows.append((name, pn, pps, pp, wall))
                print(f"  p{p} {name}: server decode "
                      f"{pps:.2f} tok/s ({pn} tok), prompt "
                      f"{pp:.1f} tok/s, wall {wall:.1f}s",
                      flush=True)
            mean = sum(x[2] for x in rows) / len(rows)
            all_rows.append((p, rows, mean))
            print(f"  p{p} MEAN server decode: {mean:.2f} tok/s",
                  flush=True)
        scrape_init(logpath)
        return all_rows
    finally:
        if proc is not None:
            kill_tree(proc.pid)
        time.sleep(5)


m42 = run_config("MATCH42 (-ngl 42 = LM Studio effective)",
                 ["-ngl", "42"], "settings-diff-match42.log", 3)
b34 = run_config("BRIDGE34 (-ngl 34 = Arm 2 bridge config)",
                 ["-ngl", "34"], "settings-diff-bridge34.log", 2)

print("\n===== SUMMARY (server-reported decode tok/s) =====",
      flush=True)
print("LM Studio (ngl 42, log timings): code 50.34/51.29, "
      "math 51.29/51.19, story 51.59/51.62, chat 51.36/51.42 "
      "-- mean ~51.3", flush=True)
for label, res in (("MATCH42", m42), ("BRIDGE34", b34)):
    if res:
        for p, _, mean in res:
            print(f"{label} pass{p}: MEAN {mean:.2f}", flush=True)
    else:
        print(f"{label}: FAILED", flush=True)
print("RAM free at end (GB):", ram_free(), flush=True)
print("SETTINGS-DIFF-STANDALONE DONE", flush=True)
