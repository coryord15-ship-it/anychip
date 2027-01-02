# fmt-download.py -- Bob #23 format shootout, step 1:
# recon + download UD-IQ3_XXS from unsloth/
# Qwen3-Coder-30B-A3B-Instruct-GGUF to
# D:\YourProject\moe-arm2\formats\. Verify byte size
# against the repo listing (12,848,766,112) and the
# HEAD x-linked-size, then SHA-256 against the repo
# LFS oid. ASCII only.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

FMT_DIR = r"D:\YourProject\moe-arm2\formats"
FNAME = "Qwen3-Coder-30B-A3B-Instruct-UD-IQ3_XXS.gguf"
DEST = os.path.join(FMT_DIR, FNAME)
URL = ("https://huggingface.co/unsloth/"
       "Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/main/"
       + FNAME)
REPO_SIZE = 12848766112
REPO_SHA256 = ("d6b85d2b6633c55be3751848acc74fab40d28d93"
               "b27dabacd96ceabe10962057")
WORK = r"D:\YourProject\moe-arm2"
B12843 = os.path.join(WORK, "vulkan-official", "b12843")
FORK = os.path.join(WORK, "fork")
LM = "http://127.0.0.1:1298"

os.makedirs(FMT_DIR, exist_ok=True)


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


print("=== recon ===", flush=True)
try:
    loaded = lm_loaded()
    print("LM loaded:", loaded if loaded else "(none)",
          flush=True)
except Exception as e:
    print("LM check ERR:", repr(e), flush=True)

r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "$os = Get-CimInstance Win32_OperatingSystem; "
     "$d = Get-PSDrive D; "
     "'RAMfreeGB={0:N1} DfreeGB={1:N1}' -f "
     "($os.FreePhysicalMemory/1MB), ($d.Free/1GB)"],
    capture_output=True, text=True, timeout=60)
print((r.stdout or "").strip(), flush=True)

for label, folder in (("b12843", B12843), ("fork", FORK)):
    for name in ("llama-bench.exe", "llama-perplexity.exe",
                 "llama-server.exe"):
        p = os.path.join(folder, name)
        print(f"  {label} {name}: "
              f"exists={os.path.isfile(p)}", flush=True)

for name in ("kl-text.txt", "base.kld"):
    p = os.path.join(WORK, name)
    print(f"  work {name}: exists={os.path.isfile(p)} "
          f"size={os.path.getsize(p) if os.path.isfile(p) else '-'}",
          flush=True)

print("\n=== HEAD check ===", flush=True)
r = subprocess.run(["curl.exe", "-sI", URL],
                   capture_output=True, text=True, timeout=120)
expected = None
for line in (r.stdout or "").splitlines():
    s = line.strip()
    print("  " + s[:200], flush=True)
    low = s.lower()
    if low.startswith("x-linked-size:"):
        try:
            expected = int(s.split(":", 1)[1].strip())
        except ValueError:
            pass
print("HEAD expected bytes:", expected, flush=True)
print("repo listed bytes:  ", REPO_SIZE, flush=True)

if os.path.isfile(DEST):
    print("existing dest size:", os.path.getsize(DEST),
          flush=True)

print("\n=== downloading (resume on) ===", flush=True)
logpath = os.path.join(WORK, "fmt-download.log")
lf = open(logpath, "w")
proc = subprocess.Popen(
    ["curl.exe", "-L", "--retry", "5", "--retry-delay", "10",
     "-C", "-", "-o", DEST, URL],
    stdout=lf, stderr=subprocess.STDOUT)
t0 = time.time()
last = -1
while proc.poll() is None:
    time.sleep(30)
    sz = os.path.getsize(DEST) if os.path.isfile(DEST) else 0
    if sz != last:
        pct = (f"{100.0 * sz / REPO_SIZE:.1f}%")
        print(f"  {sz / 2**30:.2f} GB ({pct}) "
              f"@ {time.time() - t0:.0f}s", flush=True)
        last = sz
    if time.time() - t0 > 3000:
        print("  download exceeding 50 min; killing",
              flush=True)
        proc.kill()
        break
rc = proc.wait()
lf.close()
final = os.path.getsize(DEST) if os.path.isfile(DEST) else -1
print(f"curl rc={rc} final size={final}", flush=True)
print(f"size == repo listed: {final == REPO_SIZE}",
      flush=True)
print(f"size == HEAD: {final == expected}", flush=True)
print(f"elapsed={time.time() - t0:.0f}s", flush=True)

if final == REPO_SIZE:
    print("\n=== SHA-256 (certutil) ===", flush=True)
    r = subprocess.run(["certutil", "-hashfile", DEST,
                        "SHA256"],
                       capture_output=True, text=True,
                       timeout=1200)
    out = (r.stdout or "").replace(" ", "").replace("\r", "")
    got = ""
    for line in out.splitlines():
        s = line.strip().lower()
        if len(s) == 64 and all(
                c in "0123456789abcdef" for c in s):
            got = s
            break
    print("sha256:", got, flush=True)
    print("sha256 == repo LFS oid:", got == REPO_SHA256,
          flush=True)
else:
    print("SKIP sha256: size mismatch", flush=True)

print("FMT-DOWNLOAD DONE", flush=True)
