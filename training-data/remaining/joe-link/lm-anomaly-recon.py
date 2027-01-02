# lm-anomaly-recon.py -- LM anomaly hunt, recon pass.
# READ-ONLY. Dumps: Q3 + Q4 concrete configs, installed
# backends, LM Studio version, lms CLI presence, the
# .internal config-store listing, current machine
# state, and the effective engine params recorded in
# the newest server log (flash attn / KV type / mmap /
# threads / ctx lines from the Batch 1 hosted loads).
# ASCII only.
import glob
import json
import os
import subprocess
import sys
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
LMS = os.path.join(USER, ".lmstudio")
LM = "http://127.0.0.1:1298"


def show(path, limit=4000):
    print(f"--- {path} ---", flush=True)
    try:
        with open(path, errors="replace") as f:
            txt = f.read()
        print(txt[:limit] if txt else "(empty)", flush=True)
    except OSError as e:
        print(f"(unreadable: {e})", flush=True)


def http(path, timeout=10):
    req = urllib.request.Request(LM + path)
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

    try:
        walk(http("/api/v0/models"))
    except Exception as e:
        return [f"(api error: {e})"]
    return found


print("=== machine state ===", flush=True)
print("LM loaded:", lm_loaded() or "(none)", flush=True)
r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "(Get-CimInstance Win32_OperatingSystem) | "
     "ForEach-Object { '{0:N1}' -f "
     "($_.FreePhysicalMemory/1MB) }"],
    capture_output=True, text=True, timeout=60)
print("RAM free (GB):", (r.stdout or "").strip(), flush=True)

print("\n=== LM Studio version ===", flush=True)
for exe in (r"C:\Program Files\LM Studio\LM Studio.exe",
            os.path.join(USER, "AppData", "Local",
                         "Programs", "LM Studio",
                         "LM Studio.exe")):
    if os.path.exists(exe):
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             f"(Get-Item '{exe}').VersionInfo | "
             "ForEach-Object { 'FileVersion=' + "
             "$_.FileVersion + ' ProductVersion=' + "
             "$_.ProductVersion }"],
            capture_output=True, text=True, timeout=60)
        print(exe, "->", (r.stdout or "").strip(), flush=True)

print("\n=== concrete configs ===", flush=True)
base = os.path.join(LMS, ".internal",
                    "user-concrete-model-default-config")
for p in sorted(glob.glob(os.path.join(base, "*", "*",
                                       "*.json"))):
    show(p)

print("\n=== .internal listing ===", flush=True)
internal = os.path.join(LMS, ".internal")
try:
    for name in sorted(os.listdir(internal)):
        print(" ", name, flush=True)
except OSError as e:
    print("(unreadable:", e, ")", flush=True)

print("\n=== backends installed ===", flush=True)
bk = os.path.join(LMS, "extensions", "backends")
try:
    for name in sorted(os.listdir(bk)):
        print(" ", name, flush=True)
        sub = os.path.join(bk, name)
        if os.path.isdir(sub):
            try:
                for s2 in sorted(os.listdir(sub))[:12]:
                    print("    ", s2, flush=True)
            except OSError:
                pass
except OSError as e:
    print("(unreadable:", e, ")", flush=True)

print("\n=== lms CLI ===", flush=True)
lms = os.path.join(LMS, "bin", "lms.exe")
print("lms.exe exists:", os.path.exists(lms), flush=True)
if os.path.exists(lms):
    for args in (["--version"], ["runtime", "--help"]):
        try:
            r = subprocess.run([lms] + args,
                               capture_output=True, text=True,
                               timeout=60)
            out = ((r.stdout or "") + (r.stderr or ""))
            print(f"$ lms {' '.join(args)} ->",
                  out.strip()[:1200], flush=True)
        except Exception as e:
            print(f"$ lms {' '.join(args)} failed: {e}",
                  flush=True)

print("\n=== newest server log: effective params ===",
      flush=True)
logs = sorted(glob.glob(os.path.join(
    LMS, "server-logs", "*", "*.log")),
    key=lambda p: os.path.getmtime(p))
print("log files:", [os.path.basename(p) for p in logs],
      flush=True)
if logs:
    newest = logs[-1]
    print("newest:", newest, flush=True)
    try:
        with open(newest, errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as e:
        lines = []
        print("(read failed:", e, ")", flush=True)
    keys = ("flash", "cache_type", "kv_cache", "kv cache",
            "mmap", "n_ctx", "context_length", "threads",
            "offload", "n_gpu", "fit_params", "buffer size",
            "kv self", "type_k", "type_v", "graph",
            "parallel")
    hits = [ln for ln in lines
            if any(k in ln.lower() for k in keys)]
    print(f"param-ish lines: {len(hits)}; last 45:",
          flush=True)
    for ln in hits[-45:]:
        print("  ", ln.strip()[:240], flush=True)
    pe = [ln for ln in lines if "prompt eval time" in ln]
    print(f"prompt eval lines in file: {len(pe)}; last 4:",
          flush=True)
    for ln in pe[-4:]:
        print("  ", ln.strip()[:240], flush=True)

print("\nLM-ANOMALY-RECON DONE", flush=True)
