# q3-download.py -- STEP 2a: download UD-Q3_K_XL (13.8 GB)
# from unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF into LM
# Studio's model folder (Cory-approved), plus the KL text
# (Frankenstein, Project Gutenberg #84) to the moe-arm2
# work folder. curl with resume; size polled, compact log.
# ASCII only.
import os
import subprocess
import sys
import time

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

DEST_DIR = r"~\.lmstudio\models\unsloth\Qwen3-Coder-30B-A3B-Instruct-GGUF"
DEST = os.path.join(DEST_DIR,
                    "Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
URL = ("https://huggingface.co/unsloth/"
       "Qwen3-Coder-30B-A3B-Instruct-GGUF/resolve/main/"
       "Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
WORK = r"D:\YourProject\moe-arm2"
KLTXT = os.path.join(WORK, "kl-text.txt")
KLURL = "https://www.gutenberg.org/files/84/84-0.txt"
FORK = os.path.join(WORK, "fork")

os.makedirs(DEST_DIR, exist_ok=True)
os.makedirs(WORK, exist_ok=True)

print("=== HEAD check ===", flush=True)
r = subprocess.run(["curl.exe", "-sI", URL],
                   capture_output=True, text=True, timeout=120)
expected = None
for line in (r.stdout or "").splitlines():
    print("  " + line.strip()[:200], flush=True)
    if line.lower().startswith("content-length:"):
        try:
            expected = int(line.split(":", 1)[1].strip())
        except ValueError:
            pass
print("expected bytes:", expected, flush=True)

if os.path.isfile(DEST):
    print("existing dest size:", os.path.getsize(DEST),
          flush=True)

print("\n=== downloading model (resume on) ===", flush=True)
logpath = os.path.join(WORK, "q3-download.log")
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
        pct = (f"{100.0 * sz / expected:.1f}%"
               if expected else "?")
        print(f"  {sz / 2**30:.2f} GB ({pct}) "
              f"@ {time.time() - t0:.0f}s", flush=True)
        last = sz
    if time.time() - t0 > 6600:
        print("  download exceeding 110 min; killing", flush=True)
        proc.kill()
        break
rc = proc.wait()
lf.close()
final = os.path.getsize(DEST) if os.path.isfile(DEST) else -1
print(f"curl rc={rc} final size={final} expected={expected} "
      f"match={final == expected} "
      f"elapsed={time.time() - t0:.0f}s", flush=True)
try:
    with open(logpath, "r", errors="replace") as f:
        tail = f.read()[-600:]
    print("curl log tail:", tail.replace("\r", "\n")[-600:],
          flush=True)
except OSError:
    pass

print("\n=== KL text ===", flush=True)
r = subprocess.run(["curl.exe", "-sL", "-o", KLTXT, KLURL],
                   capture_output=True, text=True, timeout=300)
print("curl rc:", r.returncode, flush=True)
if os.path.isfile(KLTXT):
    data = open(KLTXT, "rb").read()
    print(f"kl-text bytes: {len(data)} words: "
          f"{len(data.split())}", flush=True)
    print("head:", data[:120].decode("utf-8", "replace")
          .replace("\r\n", " | "), flush=True)

print("\n=== fork tools check ===", flush=True)
for name in ("llama-bench.exe", "llama-perplexity.exe",
             "llama-server.exe", "llama-cli.exe"):
    p = os.path.join(FORK, name)
    print(f"  {name}: exists={os.path.isfile(p)} "
          f"size={os.path.getsize(p) if os.path.isfile(p) else '-'}",
          flush=True)
print("Q3-DOWNLOAD DONE", flush=True)
