# settings-diff-lm.py -- STEP 1a: load the 30B Q4_K_M in LM
# Studio via its saved concrete config (0.7 / ctx 16384),
# scrape the EFFECTIVE llama.cpp settings from the server
# log, and run the Arm 1/2 battery twice timed by the
# server log's own timing lines (prompt eval / eval).
# Guard: refuse unless LM Studio is verified empty.
# ASCII only.
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "http://127.0.0.1:1298"
MODEL = "qwen3-coder-30b-a3b-instruct"
USER = r"~"
LOG = os.path.join(USER, ".lmstudio", "server-logs",
                   "2026-11", "2026-11-28.1.log")
CFG = os.path.join(
    USER, ".lmstudio", ".internal",
    "user-concrete-model-default-config", "lmstudio-community",
    "Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf.json")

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


def call(path, payload=None, timeout=600):
    url = BASE + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def loaded_models():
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

    walk(call("/api/v0/models", timeout=30))
    return found


def ram_free():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


def log_size():
    try:
        return os.path.getsize(LOG)
    except OSError:
        return 0


def log_from(offset):
    try:
        with open(LOG, "r", errors="replace") as f:
            f.seek(offset)
            return f.read()
    except OSError as e:
        return f"(log read failed: {e})"


print("=== concrete config on disk (read-only) ===", flush=True)
try:
    with open(CFG) as f:
        print(f.read(), flush=True)
except OSError as e:
    print("  ERR", repr(e), flush=True)

print("\n=== OOM guard ===", flush=True)
loaded = loaded_models()
print("loaded now:", loaded if loaded else "(none)", flush=True)
if loaded:
    print("ABORT: LM Studio not empty.", flush=True)
    sys.exit(0)
print("RAM free before load (GB):", ram_free(), flush=True)

off0 = log_size()
print("log offset before load:", off0, flush=True)

print(f"\n=== JIT load {MODEL} ===", flush=True)
t0 = time.time()
call("/v1/chat/completions",
     {"model": MODEL,
      "messages": [{"role": "user", "content": "Say OK."}],
      "max_tokens": 4, "temperature": 0},
     timeout=1200)
print(f"load + first tokens: {time.time() - t0:.1f}s", flush=True)
print("loaded after:", loaded_models(), flush=True)
print("RAM free after load (GB):", ram_free(), flush=True)
time.sleep(3)

print("\n=== EFFECTIVE SETTINGS (server log, load section) ===",
      flush=True)
chunk = log_from(off0)
keys = ("llama_context:", "llama_kv_cache", "llama_model_loader:",
        "offloaded", "n_threads", "n_batch", "n_ubatch",
        "flash", "type_k", "type_v", "kv self", "KV self",
        "mmap", "model buffer", "compute buffer", "graph split",
        "n_gpu_layers", "gpu_layers", "main_gpu", "tensor_split",
        "cache size", "cache type", "n_ctx", "s_copy",
        "attention", "rope", "yarn", "defrag", "swa")
seen = set()
n = 0
for line in chunk.splitlines():
    low = line.lower()
    if any(k.lower() in low for k in keys):
        s = line.strip()[:240]
        if s in seen:
            continue
        seen.add(s)
        print("  SET: " + s, flush=True)
        n += 1
        if n >= 300:
            print("  SET: ... (cap)", flush=True)
            break

off1 = log_size()
print("\n=== battery x2 via LM Studio ===", flush=True)
resp_keys_printed = False
for p in (1, 2):
    for name, prompt in PROMPTS:
        r = call("/v1/chat/completions",
                 {"model": MODEL,
                  "messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 300, "temperature": 0},
                 timeout=1200)
        out_tok = r.get("usage", {}).get("completion_tokens", 0)
        print(f"  pass{p} {name}: completion_tokens={out_tok}",
              flush=True)
        if not resp_keys_printed:
            print("  response top-level keys:",
                  sorted(r.keys()), flush=True)
            if "timings" in r:
                print("  timings:", r["timings"], flush=True)
            resp_keys_printed = True
    time.sleep(2)

print("\n=== SERVER TIMING LINES (from log, in order) ===",
      flush=True)
time.sleep(3)
chunk2 = log_from(off1)
pat = re.compile(
    r"(prompt eval time|eval time|total time)\s*=.*", re.I)
m = 0
for line in chunk2.splitlines():
    mm = pat.search(line)
    if mm:
        print("  TIME: " + mm.group(0).strip()[:200], flush=True)
        m += 1
print(f"  ({m} timing lines)", flush=True)

print("\nRAM free at end (GB):", ram_free(), flush=True)
print("SETTINGS-DIFF-LM DONE", flush=True)
