# n5-help.py -- N5 recon: exact speculative-decoding flag
# spellings + defaults from THIS build's llama-server --help.
# ASCII only.
import subprocess
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

SERVER = (r"D:\YourProject\moe-arm2\vulkan-official\b12843"
          r"\llama-server.exe")

r = subprocess.run([SERVER, "--help"], capture_output=True,
                   text=True, timeout=120)
out = (r.stdout or "") + (r.stderr or "")
print("help rc:", r.returncode, "chars:", len(out), flush=True)
for line in out.splitlines():
    low = line.lower()
    if "spec" in low or "ngram" in low or "draft" in low:
        print("H|" + line.rstrip(), flush=True)
print("N5-HELP DONE", flush=True)
