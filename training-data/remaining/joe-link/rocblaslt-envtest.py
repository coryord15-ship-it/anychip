# rocblaslt-envtest.py -- CONTROLLED TEST, non-destructive.
# Hypothesis: the vendor libhipblaslt.dll cannot find its
# Tensile library because LM Studio's vendor package ships
# NO hipblaslt/library dir, and HIPBLASLT_TENSILE_LIBPATH
# is unset. Working gfx1201 hipBLASLt data exists only in
# the torch venv (TheRock layout):
#   _rocm_sdk_libraries\bin\hipblaslt\library\gfx1201\
#     TensileLibrary_lazy_gfx1201.dat.zlib (2,695 B) + 292
#     files / ~170 MB of .co + .dat.zlib
# Ladder (env var on the server process only; nothing on
# disk changes except run D's staging dir under
# D:\YourProject\moe-arm2):
#   A baseline: no env           (expect error + ~51)
#   B env -> ...\hipblaslt\library\gfx1201
#   C env -> ...\hipblaslt\library        (if B errors)
#   D env -> staging copy with the lazy index decompressed
#            to plain .dat                     (if C errors)
# Battery timed by server timings, 2 passes x 4 prompts.
# Guard: LM Studio empty. Trees killed. ASCII only.
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import zlib

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
BACKEND = os.path.join(
    USER, ".lmstudio", "extensions", "backends",
    "llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0")
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
SERVER = os.path.join(BACKEND, "llama-server.exe")
WORK = r"D:\YourProject\moe-arm2"
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
SDK_HIPBLASLT_LIB = (
    r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"
    r"\Lib\site-packages\_rocm_sdk_libraries\bin\hipblaslt"
    r"\library")
SDK_GFX = os.path.join(SDK_HIPBLASLT_LIB, "gfx1201")
STAGE = os.path.join(WORK, "hipblaslt-stage-gfx1201")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")

PROMPTS = [
    ("code",
     "Write a Python function that implements a binary search "
     "tree with insert, delete, and in-order traversal. "
     "Include docstrings and example usage."),
    ("math",
     "Prove that the sum of the first n odd numbers equals n "
     "squared, then compute the sum of the first 500 odd "
     "numbers step by step."),
    ("story",
     "Write the opening of a fantasy story about a lighthouse "
     "keeper who finds a door in the sea caves below the "
     "lighthouse."),
    ("chat",
     "Explain how to change a bicycle tire, then give tips "
     "for avoiding flat tires in the future."),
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


def chat(prompt, max_tokens):
    r = http(BASE, "/v1/chat/completions",
             {"messages": [{"role": "user", "content": prompt}],
              "max_tokens": max_tokens, "temperature": 0},
             timeout=1200)
    return r.get("timings", {}) or {}


def log_hits(logpath):
    hits = []
    try:
        with open(logpath, errors="replace") as f:
            for line in f:
                low = line.lower()
                if ("tensile" in low or "rocblaslt" in low
                        or "hipblaslt" in low
                        or "heuristic" in low):
                    hits.append(line.rstrip()[:220])
    except OSError:
        pass
    return hits


def run_config(tag, extra_env):
    print(f"===== CONFIG {tag} =====", flush=True)
    if extra_env:
        for k, v in extra_env.items():
            print(f"  env {k} = {v}", flush=True)
    else:
        print("  env (none added)", flush=True)
    logpath = os.path.join(TMP, f"rocblaslt-{tag}.log")
    env = dict(os.environ)
    env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN
                   + os.pathsep + env.get("PATH", ""))
    if extra_env:
        env.update(extra_env)
    args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
            "--port", str(PORT), "-c", "16384", "-t", "12",
            "-np", "1", "-ngl", "99", "-fa", "1",
            "-ctk", "q8_0", "-ctv", "q8_0"]
    proc = None
    result = {"tag": tag, "means": [], "error": True}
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
            print("  NOT HEALTHY", flush=True)
            return result
        for p in (1, 2):
            rows = []
            for name, prompt in PROMPTS:
                tm = chat(prompt, 300)
                pps = tm.get("predicted_per_second", 0.0)
                rows.append(pps)
                print(f"  p{p} {name}: {pps:.2f} tok/s",
                      flush=True)
            mean = sum(rows) / len(rows)
            result["means"].append(mean)
            print(f"  p{p} MEAN: {mean:.2f} tok/s", flush=True)
    finally:
        if proc is not None:
            subprocess.run(["taskkill", "/PID", str(proc.pid),
                            "/T", "/F"], capture_output=True,
                           text=True, timeout=30)
        time.sleep(5)
    hits = log_hits(logpath)
    err_lines = [h for h in hits if "error" in h.lower()
                 or "cannot" in h.lower()
                 or "could not" in h.lower()]
    print(f"  log: {len(hits)} tensile/blaslt lines, "
          f"{len(err_lines)} error lines", flush=True)
    for h in hits[:12]:
        print("   |", h, flush=True)
    result["error"] = len(err_lines) > 0
    result["err_lines"] = err_lines[:4]
    return result


print("=== guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)", flush=True)
if loaded:
    print("ABORT.", flush=True)
    sys.exit(0)

results = []
results.append(run_config("A-baseline", None))
b = run_config("B-gfx1201dir",
               {"HIPBLASLT_TENSILE_LIBPATH": SDK_GFX})
results.append(b)
if b["error"]:
    c = run_config("C-librarydir",
                   {"HIPBLASLT_TENSILE_LIBPATH":
                    SDK_HIPBLASLT_LIB})
    results.append(c)
    if c["error"]:
        print("=== staging for run D ===", flush=True)
        if os.path.isdir(STAGE):
            shutil.rmtree(STAGE)
        shutil.copytree(SDK_GFX, STAGE)
        src = os.path.join(
            STAGE, "TensileLibrary_lazy_gfx1201.dat.zlib")
        dst = os.path.join(
            STAGE, "TensileLibrary_lazy_gfx1201.dat")
        with open(src, "rb") as f:
            raw = zlib.decompress(f.read())
        with open(dst, "wb") as f:
            f.write(raw)
        print(f"  staged {STAGE}; decompressed lazy index "
              f"-> {len(raw):,} B plain .dat", flush=True)
        d = run_config("D-staged-plain-dat",
                       {"HIPBLASLT_TENSILE_LIBPATH": STAGE})
        results.append(d)

print("=== SUMMARY ===", flush=True)
for r in results:
    means = ", ".join(f"{m:.2f}" for m in r["means"])
    print(f"  {r['tag']}: means [{means}]  "
          f"tensile-error={'YES' if r['error'] else 'NO'}",
          flush=True)
print("ENVTEST DONE", flush=True)
