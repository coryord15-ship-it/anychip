# moe-arm2-proof.py -- Arm 2 route proof: standalone vendor
# llama-server (ROCm backend 2.83.0) on the SMALL MoE model
# (gpt-oss-20B, fits fully in VRAM). Vendor bin on PATH (the
# libhipblas.dll fix). Hard timeouts everywhere; tree killed
# in finally. Plain job (system Python). ASCII only.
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
    "gpt-oss-20b-GGUF", "gpt-oss-20b-MXFP4.gguf")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
LOG = os.path.join(os.environ.get("TEMP", r"C:\Windows\Temp"),
                   "moe-arm2-proof-server.log")

CODE_PROMPT = ("Write a Python function that implements a binary "
               "search tree with insert, delete, and in-order "
               "traversal. Include docstrings and example usage.")


def http(path, payload=None, timeout=30):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def kill_tree(pid):
    subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                   capture_output=True, text=True, timeout=30)
    print(f"tree killed (pid {pid})", flush=True)


def log_tail(n=40):
    try:
        with open(LOG, "r", errors="replace") as f:
            lines = f.read().splitlines()
        for line in lines[-n:]:
            print("  LOG: " + line, flush=True)
    except OSError as e:
        print("  (no log readable:", e, ")", flush=True)


env = dict(os.environ)
env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN + os.pathsep
               + env.get("PATH", ""))

args = [os.path.join(BACKEND, "llama-server.exe"),
        "-m", MODEL,
        "--host", "127.0.0.1", "--port", str(PORT),
        "-c", "16384", "-ngl", "99", "-t", "12"]
print("launch:", " ".join(args), flush=True)

proc = None
try:
    lf = open(LOG, "w")
    proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                            env=env, cwd=BACKEND)
    print("server pid:", proc.pid, flush=True)

    deadline = time.time() + 240
    healthy = False
    while time.time() < deadline:
        if proc.poll() is not None:
            print("SERVER EXITED EARLY, rc:", proc.returncode,
                  flush=True)
            break
        try:
            r = http("/health", timeout=5)
            print("health:", r, flush=True)
            healthy = True
            break
        except Exception:
            time.sleep(3)
    if not healthy:
        print("NOT HEALTHY within 240s (dead port + live process "
              "= suspected modal-dialog hang)", flush=True)
        log_tail()
        sys.exit(0)
    print(f"healthy after load; polling took until "
          f"{240 - (deadline - time.time()):.0f}s window", flush=True)

    t0 = time.time()
    r = http("/v1/chat/completions",
             {"messages": [{"role": "user", "content": CODE_PROMPT}],
              "max_tokens": 300, "temperature": 0},
             timeout=600)
    dt = time.time() - t0
    usage = r.get("usage", {})
    out_tok = usage.get("completion_tokens", 0)
    print(f"code prompt: {out_tok} tokens in {dt:.1f}s = "
          f"{out_tok / dt if dt else 0:.2f} tok/s", flush=True)
    print("usage:", usage, flush=True)
    log_tail(60)
    print("PROOF OK", flush=True)
finally:
    if proc is not None:
        try:
            kill_tree(proc.pid)
        except Exception as e:
            print("kill failed:", repr(e), flush=True)
print("PROOF DONE", flush=True)
