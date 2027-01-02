# n5-combo-probe.py -- N5 grid completion recon: verify the
# combined --spec-type spelling for running ngram-mod and
# ngram-map-k4v together on THIS build (b12843).
# 1) dump --help lines mentioning spec/ngram/draft.
# 2) test-launch llama-server with
#    --spec-type ngram-mod,ngram-map-k4v (stacked base args),
#    wait for /health, print log lines mentioning spec,
#    then kill. If the build rejects the spelling the
#    server exits early and the log shows why.
# ASCII only.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
SERVER = os.path.join(VK, "llama-server.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
PORT = 18098
BASE = f"http://127.0.0.1:{PORT}"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")

r = subprocess.run([SERVER, "--help"], capture_output=True,
                   text=True, timeout=120)
out = (r.stdout or "") + (r.stderr or "")
print("help rc:", r.returncode, "chars:", len(out), flush=True)
for line in out.splitlines():
    low = line.lower()
    if "spec" in low or "ngram" in low or "draft" in low:
        print("H|" + line.rstrip(), flush=True)


def http_get(path, timeout=5):
    req = urllib.request.Request(BASE + path)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


logpath = os.path.join(TMP, "n5-combo-probe.log")
args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
        "--port", str(PORT), "-c", "16384",
        "-ctk", "q8_0", "-ctv", "q8_0",
        "-t", "12", "-np", "1", "-ngl", "99",
        "-fa", "1", "--ubatch-size", "2048", "--jinja",
        "--spec-type", "ngram-mod,ngram-map-k4v"]
print("PROBE launch:", " ".join(args), flush=True)
lf = open(logpath, "w")
proc = subprocess.Popen(args, stdout=lf,
                        stderr=subprocess.STDOUT, cwd=VK)
print("PROBE pid:", proc.pid, flush=True)
healthy = False
deadline = time.time() + 300
while time.time() < deadline:
    if proc.poll() is not None:
        print("PROBE: SERVER EXITED EARLY rc=",
              proc.returncode, flush=True)
        break
    try:
        http_get("/health", timeout=5)
        healthy = True
        break
    except Exception:
        time.sleep(4)
print("PROBE healthy:", healthy, flush=True)
lf.flush()
try:
    with open(logpath, encoding="utf-8",
              errors="replace") as f:
        lines = f.read().splitlines()
    hits = [ln for ln in lines
            if any(k in ln.lower() for k in
                   ("spec", "ngram", "error", "unknown",
                    "invalid"))]
    print(f"PROBE log spec/error lines: {len(hits)}",
          flush=True)
    for ln in hits[:30]:
        print("   log|", ln.rstrip()[:220], flush=True)
    print("PROBE log tail:", flush=True)
    for ln in lines[-8:]:
        print("   log|", ln.rstrip()[:220], flush=True)
except Exception as e:
    print("PROBE log read failed:", repr(e), flush=True)

if proc.poll() is None:
    subprocess.run(["taskkill", "/PID", str(proc.pid),
                    "/T", "/F"], capture_output=True,
                   text=True, timeout=30)
    print("PROBE: server tree killed", flush=True)
time.sleep(5)
print("N5-COMBO-PROBE DONE", flush=True)
