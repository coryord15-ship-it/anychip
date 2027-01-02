# rocblaslt-envtest2.py -- follow-up to envtest.
# Baseline already showed 143 tok/s WITH the error, so
# decode is not capped by the missing hipBLASLt library.
# Two open questions:
#  (1) Does the Tensile fallback bite PREFILL (large-M
#      GEMM) on the ROCm server? Measure prompt_per_second
#      on a ~4096-token prompt, baseline env.
#  (2) If EVERY .dat.zlib in the gfx1201 tree is
#      decompressed to plain .dat in a staging dir, does
#      the vendor DLL finally LOAD the library (error
#      gone)? And if so, does anything move?
# Non-destructive: staging lives under D:\YourProject\
# moe-arm2. Guard: LM Studio empty. ASCII only.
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
SDK_GFX = (
    r"D:\YourProject\gpu-driver-research\windows\venv-rocm10"
    r"\Lib\site-packages\_rocm_sdk_libraries\bin\hipblaslt"
    r"\library\gfx1201")
STAGE2 = os.path.join(WORK, "hipblaslt-stage2-gfx1201")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")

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

DECODE_PROMPT = ("Write a Python function that implements a "
                 "binary search tree with insert, delete, "
                 "and in-order traversal. Include docstrings "
                 "and example usage.")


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
        parts = (r.stdout or "").strip().replace(
            ",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


def chat(prompt, max_tokens):
    r = http(BASE, "/v1/chat/completions",
             {"messages": [{"role": "user",
                            "content": prompt}],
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
    logpath = os.path.join(TMP, f"rocblaslt2-{tag}.log")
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
    out = {"tag": tag, "error": True}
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
            return out
        print("  GPU (ded, shared MB):", gpu_mem(),
              " RAM free GB:", ram_free(), flush=True)
        # warm decode first (also warms the server)
        tm = chat(DECODE_PROMPT, 300)
        print(f"  decode warm: "
              f"{tm.get('predicted_per_second', 0):.2f} tok/s",
              flush=True)
        # prefill: long prompt, tiny generation, twice
        for i in (1, 2):
            tm = chat(LONG_PROMPT, 16)
            pn = tm.get("prompt_n", 0)
            pps = tm.get("prompt_per_second", 0.0)
            print(f"  prefill {i}: prompt_n={pn} "
                  f"prompt {pps:.1f} tok/s", flush=True)
            out.setdefault("prefill", []).append(pps)
            out["prompt_n"] = pn
        tm = chat(DECODE_PROMPT, 300)
        dec = tm.get("predicted_per_second", 0.0)
        out["decode"] = dec
        print(f"  decode after prefill: {dec:.2f} tok/s",
              flush=True)
    finally:
        if proc is not None:
            subprocess.run(["taskkill", "/PID", str(proc.pid),
                            "/T", "/F"], capture_output=True,
                           text=True, timeout=30)
        time.sleep(5)
    hits = log_hits(logpath)
    errs = [h for h in hits if "error" in h.lower()
            or "cannot" in h.lower()
            or "could not" in h.lower()]
    print(f"  log: {len(hits)} tensile lines, "
          f"{len(errs)} error lines", flush=True)
    for h in hits[:8]:
        print("   |", h, flush=True)
    out["error"] = len(errs) > 0
    return out


print("=== guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)",
      flush=True)
if loaded:
    print("ABORT.", flush=True)
    sys.exit(0)

print("=== staging2: full decompress ===", flush=True)
if os.path.isdir(STAGE2):
    shutil.rmtree(STAGE2)
shutil.copytree(SDK_GFX, STAGE2)
n_dec = 0
for dp, dn, fn in os.walk(STAGE2):
    for f in fn:
        if f.lower().endswith(".dat.zlib"):
            src = os.path.join(dp, f)
            dst = src[:-len(".zlib")]
            with open(src, "rb") as fh:
                raw = zlib.decompress(fh.read())
            with open(dst, "wb") as fh:
                fh.write(raw)
            n_dec += 1
print(f"  staged {STAGE2}; decompressed {n_dec} .dat.zlib "
      f"-> .dat", flush=True)

f_base = run_config("F-baseline-prefill", None)
e_full = run_config("E-staged-full-decompressed",
                    {"HIPBLASLT_TENSILE_LIBPATH": STAGE2})

print("=== SUMMARY2 ===", flush=True)
for r in (f_base, e_full):
    print(f"  {r['tag']}: decode={r.get('decode')} "
          f"prefill={r.get('prefill')} "
          f"prompt_n={r.get('prompt_n')} "
          f"tensile-error={'YES' if r['error'] else 'NO'}",
          flush=True)
print("ENVTEST2 DONE", flush=True)
