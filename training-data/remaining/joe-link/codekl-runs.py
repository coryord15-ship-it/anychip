# codekl-runs.py -- E3 code-domain KL runs.
# Identical tooling/protocol to the general-text
# record (fork llama-perplexity, Vulkan):
#   base:    Q4_K_M -ngl 34 writes base-code.kld
#   compare: Q3_K_XL / IQ3_XXS -ngl 99,
#            --kl-divergence --chunks 40 -t 12
# Text: kl-code-text.txt (389,680 B code corpus).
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
KLTXT = os.path.join(WORK, "kl-code-text.txt")
BASEKLD = os.path.join(WORK, "base-code.kld")
Q4 = (r"~\.lmstudio\models\lmstudio-community"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
IQ3 = os.path.join(WORK, "formats",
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
print("LM loaded:", loaded if loaded else "(none)",
      flush=True)
if loaded:
    print("ABORT: LM Studio not empty.", flush=True)
    sys.exit(0)
for p in (KLTXT, Q4, Q3, IQ3, PERP):
    ok = os.path.isfile(p)
    print(f"  exists={ok} size="
          f"{os.path.getsize(p) if ok else '-'}  {p}",
          flush=True)
    if not ok:
        print("ABORT: missing input.", flush=True)
        sys.exit(0)
print("RAM free GB:", ram_free(), flush=True)

if os.path.isfile(BASEKLD):
    os.remove(BASEKLD)
    print("removed stale base-code.kld", flush=True)


def run_perp(label, args, timeout_s):
    print(f"\n=== {label} ===", flush=True)
    print("cmd:", " ".join(args), flush=True)
    t0 = time.time()
    try:
        r = subprocess.run(args, capture_output=True,
                           text=True, timeout=timeout_s,
                           cwd=FORK)
        out = (r.stdout or "") + (r.stderr or "")
        print(out[-9000:], flush=True)
        print(f"rc={r.returncode} "
              f"wall={time.time() - t0:.0f}s", flush=True)
        return out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT at {timeout_s}s", flush=True)
        return ""


base_out = run_perp(
    "BASE: Q4_K_M writes base-code.kld",
    [PERP, "-m", Q4, "-f", KLTXT,
     "--kl-divergence-base", BASEKLD, "--chunks", "40",
     "-ngl", "34", "-t", "12"],
    4200)
print("base-code.kld exists:", os.path.isfile(BASEKLD),
      "size:", os.path.getsize(BASEKLD)
      if os.path.isfile(BASEKLD) else "-", flush=True)
print("RAM free GB:", ram_free(), flush=True)
if not os.path.isfile(BASEKLD):
    print("ABORT: base run produced no .kld.",
          flush=True)
    sys.exit(0)

q3_out = run_perp(
    "COMPARE: Q3_K_XL full GPU vs code base",
    [PERP, "-m", Q3, "-f", KLTXT,
     "--kl-divergence-base", BASEKLD, "--kl-divergence",
     "--chunks", "40", "-ngl", "99", "-t", "12"],
    4200)
print("RAM free GB:", ram_free(), flush=True)

iq3_out = run_perp(
    "COMPARE: IQ3_XXS full GPU vs code base",
    [PERP, "-m", IQ3, "-f", KLTXT,
     "--kl-divergence-base", BASEKLD, "--kl-divergence",
     "--chunks", "40", "-ngl", "99", "-t", "12"],
    4200)
print("RAM free GB:", ram_free(), flush=True)

print("\n=== KL LINES ===", flush=True)
for src, out in (("BASE-Q4", base_out), ("Q3", q3_out),
                 ("IQ3", iq3_out)):
    for line in out.splitlines():
        low = line.lower()
        if ("kl" in low or "perplexity" in low
                or "same" in low or "top token" in low):
            print(f"  [{src}] {line.strip()[:220]}",
                  flush=True)
print("CODEKL-RUNS DONE", flush=True)
