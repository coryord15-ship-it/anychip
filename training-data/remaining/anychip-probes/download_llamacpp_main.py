# ==== AnyChip card 14 unblock: download the CURRENT official llama.cpp
# Windows Vulkan release build (ggml-org/llama.cpp, tag b13721) and land
# it at D:\tools\llamacpp-vulkan-current. Verify the binaries exist and
# the bench binary lists devices before anything else runs.
import io
import os
import subprocess
import sys
import urllib.request
import zipfile

TAG = "b13721"
ASSET = "llama-b13721-bin-win-vulkan-x64.zip"
URL = ("https://github.com/ggml-org/llama.cpp/releases/download/"
       "b13721/llama-b13721-bin-win-vulkan-x64.zip")
EXPECTED_SIZE = 31191694
DEST = r"D:\tools\llamacpp-vulkan-current"

print(f"DOWNLOAD {URL}", flush=True)
req = urllib.request.Request(URL, headers={"User-Agent": "anychip-fetch"})
with urllib.request.urlopen(req, timeout=600) as resp:
    data = resp.read()
print(f"DOWNLOADED_BYTES {len(data)} EXPECTED {EXPECTED_SIZE}", flush=True)
if len(data) != EXPECTED_SIZE:
    print("SIZE_MISMATCH_ABORT", flush=True)
    sys.exit(1)

os.makedirs(DEST, exist_ok=True)
zpath = os.path.join(DEST, ASSET)
with open(zpath, "wb") as fh:
    fh.write(data)
print("ZIP_SAVED " + zpath, flush=True)

with zipfile.ZipFile(io.BytesIO(data)) as zf:
    zf.extractall(DEST)
print("EXTRACTED TO " + DEST, flush=True)

server = None
bench = None
for root, _dirs, files in os.walk(DEST):
    if "llama-server.exe" in files:
        server = os.path.join(root, "llama-server.exe")
    if "llama-bench.exe" in files:
        bench = os.path.join(root, "llama-bench.exe")
print("SERVER_EXE " + str(server), flush=True)
print("BENCH_EXE " + str(bench), flush=True)
if not server or not bench:
    print("BINARIES_MISSING_ABORT", flush=True)
    sys.exit(1)
bin_dir = os.path.dirname(server)
print("BIN_DIR " + bin_dir, flush=True)

r = subprocess.run([server, "--version"], capture_output=True, text=True,
                   timeout=120, cwd=bin_dir)
print("SERVER_VERSION_OUT:", flush=True)
print((r.stdout + r.stderr).strip()[:2000], flush=True)

r = subprocess.run([bench, "--list-devices"], capture_output=True,
                   text=True, timeout=180, cwd=bin_dir)
print("LIST_DEVICES_OUT:", flush=True)
print((r.stdout + r.stderr).strip()[:3000], flush=True)
print("=== LLAMACPP-DOWNLOAD DONE (status=done) ===", flush=True)
