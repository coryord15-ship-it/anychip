CONFIG = __CFG__  # fill_submit placeholder (unused)
import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import hashlib, io, json, os, re, subprocess, urllib.request, zipfile

def say(m): print(m, flush=True)

API = "https://api.github.com/repos/shanselman/gputaskman/releases/latest"
req = urllib.request.Request(API, headers={"User-Agent": "joe-link-install"})
rel = json.load(urllib.request.urlopen(req, timeout=60))
tag = rel["tag_name"]
say(f"LATEST {tag}")
assets = {a["name"]: a["browser_download_url"] for a in rel["assets"]}
zip_name = next((n for n in assets if re.fullmatch(r"gputaskman-.+-windows-x64\.zip", n)), None)
if not zip_name:
    say(f"NO x64 zip asset; assets={sorted(assets)}"); sys.exit(3)
sha_name = zip_name + ".sha256"
if sha_name not in assets:
    say(f"NO sha256 companion; assets={sorted(assets)}"); sys.exit(3)

DL = r"D:\tools\gputaskman-dl"; os.makedirs(DL, exist_ok=True)
def dl(url, path):
    r = urllib.request.Request(url, headers={"User-Agent": "joe-link-install"})
    with urllib.request.urlopen(r, timeout=600) as resp, open(path, "wb") as f:
        while True:
            b = resp.read(1 << 20)
            if not b: break
            f.write(b)

zp = os.path.join(DL, zip_name); sp = os.path.join(DL, sha_name)
dl(assets[zip_name], zp); dl(assets[sha_name], sp)
want = open(sp).read().split()[0].strip().lower()
got = hashlib.sha256(open(zp, "rb").read()).hexdigest()
say(f"SHA256 want={want} got={got} match={want == got}")
if want != got:
    say("HASH MISMATCH - not extracting"); sys.exit(4)

DEST = os.path.join(r"D:\tools\gputaskman", tag)
os.makedirs(DEST, exist_ok=True)
with zipfile.ZipFile(zp) as z: z.extractall(DEST)
exe = None
for root, _, files in os.walk(DEST):
    if "gputaskman.exe" in files:
        exe = os.path.join(root, "gputaskman.exe"); break
say(f"EXE {exe}")
if not exe: sys.exit(5)
try:
    p = subprocess.run([exe, "--json"], capture_output=True, text=True, timeout=120,
                       cwd=os.path.dirname(exe))
    out = (p.stdout or "") + (p.stderr or "")
    say(f"SMOKE rc={p.returncode} outlen={len(out)}")
    say("SMOKE_HEAD " + out[:1500].replace("\n", " "))
except Exception as e:
    say(f"SMOKE ERROR {e!r}")
say("=== GPUTASKMAN INSTALL DONE (status=done) ===")
