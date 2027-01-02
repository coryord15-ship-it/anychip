# fmt-kl.py -- Bob #23 format shootout, step 3a:
# perplexity + KL of UD-IQ3_XXS vs the existing
# Q4_K_M base.kld, fork llama-perplexity (Vulkan),
# identical setup to the Q3_K_XL record: kl-text.txt,
# --chunks 40, -ngl 99, -t 12. Guard: LM empty.
# ASCII only.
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
MODEL = os.path.join(WORK, "formats",
                     "Qwen3-Coder-30B-A3B-Instruct-"
                     "UD-IQ3_XXS.gguf")
LM = "http://127.0.0.1:1298"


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


print("=== guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)", flush=True)
if loaded:
    print("ABORT: LM Studio not empty.", flush=True)
    sys.exit(0)
for p in (KLTXT, BASEKLD, MODEL):
    print(f"  {p}: exists={os.path.isfile(p)} "
          f"size={os.path.getsize(p) if os.path.isfile(p) else '-'}",
          flush=True)
if not (os.path.isfile(KLTXT) and os.path.isfile(BASEKLD)
        and os.path.isfile(MODEL)):
    print("ABORT: missing input file.", flush=True)
    sys.exit(0)

args = [PERP, "-m", MODEL, "-f", KLTXT,
        "--kl-divergence-base", BASEKLD, "--kl-divergence",
        "--chunks", "40", "-ngl", "99", "-t", "12"]
print("\n=== perplexity + KL: IQ3_XXS vs Q4 base ===",
      flush=True)
print("cmd:", " ".join(args), flush=True)
t0 = time.time()
try:
    r = subprocess.run(args, capture_output=True, text=True,
                       timeout=4200, cwd=FORK)
    out = (r.stdout or "") + (r.stderr or "")
    print(out[-9000:], flush=True)
    print(f"rc={r.returncode} wall={time.time() - t0:.0f}s",
          flush=True)
except subprocess.TimeoutExpired:
    print("TIMEOUT at 4200s", flush=True)
    out = ""

print("\n=== KL LINES ===", flush=True)
for line in out.splitlines():
    low = line.lower()
    if "kl" in low or "perplexity" in low:
        print("  " + line.strip()[:220], flush=True)
print("FMT-KL DONE", flush=True)
