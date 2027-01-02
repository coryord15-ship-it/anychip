# q3-kl.py -- STEP 2c: KL divergence of Q3 vs Q4_K_M with
# the fork's llama-perplexity (Vulkan). Text: Frankenstein
# (Project Gutenberg #84), fetched with fallbacks (the
# first q3-download attempt got an HTML page instead).
# Base distribution from Q4_K_M (ngl 34 split -- the file
# cannot fully fit; split does not change the math),
# then Q3 full GPU compared against it. 40 chunks.
# Guard: LM Studio empty. ASCII only.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FORK = r"D:\YourProject\moe-arm2\fork"
PERP = os.path.join(FORK, "llama-perplexity.exe")
WORK = r"D:\YourProject\moe-arm2"
KLTXT = os.path.join(WORK, "kl-text.txt")
BASEKLD = os.path.join(WORK, "base.kld")
Q4 = (r"~\.lmstudio\models\lmstudio-community"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LM = "http://127.0.0.1:1298"

CANDIDATES = [
    "https://www.gutenberg.org/cache/epub/84/pg84.txt",
    "https://www.gutenberg.org/files/84/84-0.txt",
    "https://www.gutenberg.org/files/84/84.txt",
]


def http(path, timeout=15):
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

    walk(http("/api/v0/models"))
    return found


def ram_free():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


print("=== guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)", flush=True)
if loaded:
    print("ABORT: LM Studio not empty.", flush=True)
    sys.exit(0)

print("\n=== fetch KL text (Frankenstein, PG #84) ===",
      flush=True)
ok = False
for url in CANDIDATES:
    tmp = KLTXT + ".tmp"
    r = subprocess.run(
        ["curl.exe", "-sL", "-A", "Mozilla/5.0 (Windows NT "
         "10.0; Win64; x64)", "-o", tmp, url],
        capture_output=True, text=True, timeout=300)
    if os.path.isfile(tmp):
        data = open(tmp, "rb").read()
        good = (len(data) > 200000
                and b"Frankenstein" in data[:8000])
        print(f"  {url}: {len(data)} bytes, valid={good}",
              flush=True)
        if good:
            os.replace(tmp, KLTXT)
            ok = True
            break
        os.remove(tmp)
print("text ok:", ok, flush=True)
if not ok:
    print("ABORT: no valid text source.", flush=True)
    sys.exit(0)
data = open(KLTXT, "rb").read()
print(f"kl-text: {len(data)} bytes, {len(data.split())} words",
      flush=True)

if os.path.isfile(BASEKLD):
    os.remove(BASEKLD)
    print("removed stale base.kld", flush=True)


def run_perp(label, args, timeout_s):
    print(f"\n=== {label} ===", flush=True)
    print("cmd:", " ".join(args), flush=True)
    t0 = time.time()
    try:
        r = subprocess.run(args, capture_output=True, text=True,
                           timeout=timeout_s, cwd=FORK)
        out = (r.stdout or "") + (r.stderr or "")
        print(out[-6000:], flush=True)
        print(f"rc={r.returncode} wall={time.time() - t0:.0f}s",
              flush=True)
        return out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT at {timeout_s}s", flush=True)
        return ""


base_out = run_perp(
    "BASE: Q4_K_M writes base.kld",
    [PERP, "-m", Q4, "-f", KLTXT,
     "--kl-divergence-base", BASEKLD, "--chunks", "40",
     "-ngl", "34", "-t", "12"],
    3000)
print("base.kld exists:", os.path.isfile(BASEKLD), "size:",
      os.path.getsize(BASEKLD) if os.path.isfile(BASEKLD)
      else "-", flush=True)
print("RAM free (GB):", ram_free(), flush=True)

q3_out = run_perp(
    "COMPARE: Q3 full GPU vs base",
    [PERP, "-m", Q3, "-f", KLTXT,
     "--kl-divergence-base", BASEKLD, "--kl-divergence",
     "--chunks", "40", "-ngl", "99", "-t", "12"],
    3000)

print("\n=== KL LINES ===", flush=True)
for src, out in (("BASE", base_out), ("Q3", q3_out)):
    for line in out.splitlines():
        low = line.lower()
        if "kl" in low or "perplexity" in low:
            print(f"  [{src}] {line.strip()[:220]}", flush=True)
print("Q3-KL DONE", flush=True)
