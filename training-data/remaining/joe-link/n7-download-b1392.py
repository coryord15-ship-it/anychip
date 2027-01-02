# n7-download-b1392.py -- N7 step 1b: download the
# Lemonade llamacpp-rocm b1392 release (tag pinned),
# verify the zip SHA-256 against the release's own
# checksums.txt BEFORE use, extract, and report the
# llama-server path + version. Modeled on
# batch2-lemonade.py. ASCII only.
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\lemonade-b1392"
TAG = "b1392"
ZIPNAME = ("llama-b1392-windows-rocm-gfx120X"
           "-x64.zip")
API = ("https://api.github.com/repos/lemonade-sdk"
       "/llamacpp-rocm/releases?per_page=5")


def http_json(url, timeout=30):
    req = urllib.request.Request(
        url, headers={"User-Agent": "joe-link-n7"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


os.makedirs(ROOT, exist_ok=True)
rels = http_json(API)
pick = None
for rel in rels:
    if rel.get("tag_name") == TAG:
        assets = {a["name"]: a
                  for a in rel.get("assets", [])}
        if ZIPNAME in assets \
                and "checksums.txt" in assets:
            pick = (rel, assets)
        break
if not pick:
    print(f"RELEASE {TAG} OR ASSETS NOT FOUND",
          flush=True)
    print("N7 DOWNLOAD DONE", flush=True)
    sys.exit(0)
rel, assets = pick
print(f"release tag: {rel.get('tag_name')}; "
      f"published: {rel.get('published_at')}; "
      f"asset: {ZIPNAME}", flush=True)

zippath = os.path.join(ROOT, ZIPNAME)
chkpath = os.path.join(ROOT, "checksums.txt")
for name, dest in ((ZIPNAME, zippath),
                   ("checksums.txt", chkpath)):
    if os.path.exists(dest) \
            and os.path.getsize(dest) > 0:
        print(f"already present: {name} "
              f"({os.path.getsize(dest)} bytes)",
              flush=True)
        continue
    url = assets[name]["browser_download_url"]
    print(f"downloading {name} from {url}", flush=True)
    t0 = time.time()
    req = urllib.request.Request(
        url, headers={"User-Agent": "joe-link-n7"})
    with urllib.request.urlopen(req, timeout=180) as r, \
            open(dest, "wb") as f:
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
    print(f"  done: {os.path.getsize(dest)} bytes in "
          f"{time.time() - t0:.0f}s", flush=True)

# ---------- verify SHA-256 --------------------------
want = None
with open(chkpath, encoding="utf-8",
          errors="replace") as f:
    for line in f:
        if ZIPNAME in line:
            m = re.search(r"\b([0-9a-fA-F]{64})\b",
                          line)
            if m:
                want = m.group(1).lower()
print("checksums.txt entry for zip:", want,
      flush=True)
h = hashlib.sha256()
with open(zippath, "rb") as f:
    while True:
        chunk = f.read(1 << 22)
        if not chunk:
            break
        h.update(chunk)
got = h.hexdigest().lower()
print("zip sha256:", got, flush=True)
match = want is not None and got == want
print("SHA256 MATCH:", match, flush=True)
if not match:
    print("CHECKSUM NOT VERIFIED -- aborting, "
          "build will NOT be used", flush=True)
    print("N7 DOWNLOAD DONE", flush=True)
    sys.exit(0)

# ---------- extract ---------------------------------
build = os.path.join(ROOT, "build")
server = None
if os.path.isdir(build):
    for dirpath, _dirs, files in os.walk(build):
        if "llama-server.exe" in files:
            server = os.path.join(
                dirpath, "llama-server.exe")
            break
if server is None:
    print("extracting...", flush=True)
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"Expand-Archive -LiteralPath '{zippath}' "
         f"-DestinationPath '{build}' -Force"],
        capture_output=True, text=True, timeout=900)
    print("extract rc:", r.returncode, flush=True)
    for dirpath, _dirs, files in os.walk(build):
        if "llama-server.exe" in files:
            server = os.path.join(
                dirpath, "llama-server.exe")
            break
print("lemonade b1392 llama-server:", server,
      flush=True)
if server is None:
    print("llama-server.exe NOT FOUND in tree",
          flush=True)
    print("N7 DOWNLOAD DONE", flush=True)
    sys.exit(0)

r = subprocess.run([server, "--version"],
                   capture_output=True, text=True,
                   timeout=120,
                   cwd=os.path.dirname(server))
print("server --version rc:", r.returncode,
      flush=True)
print("version stdout:", (r.stdout or "")[:500],
      flush=True)
print("version stderr:", (r.stderr or "")[:500],
      flush=True)
print("N7 DOWNLOAD DONE", flush=True)
