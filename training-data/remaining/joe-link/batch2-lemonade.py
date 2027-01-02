# batch2-lemonade.py -- Batch 2 arm 1 (Bob #8):
# current ROCm llama.cpp build (Lemonade) vs the
# official Vulkan b12843, identical llama-bench
# protocol, alternating fresh processes.
# Protocol: -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0
# -p 512,4096 -n 128 -d 0,8192 -r 5.
# Baselines on record: Vulkan bench tg128 200.63,
# pp4096 2,830.81; ROCm vendor server decode 143.72.
# Also: does the Lemonade tree ship a hipblaslt
# library tree (the LM Studio package omission)?
# Clean-machine gate before the arm; a run whose
# shared GPU memory crosses the trip line is
# discarded + rerun. ASCII only.
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

ROOT = r"D:\YourProject\moe-arm2\lemonade-b1391"
VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
VK_BENCH = os.path.join(VK, "llama-bench.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LM = "http://127.0.0.1:1298"
TRIP_SHARED_MB = 1500.0
API = ("https://api.github.com/repos/lemonade-sdk"
       "/llamacpp-rocm/releases?per_page=10")


def http_json(url, timeout=30):
    req = urllib.request.Request(
        url, headers={"User-Agent": "joe-link-batch2"})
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

    req = urllib.request.Request(LM + "/api/v0/models")
    with urllib.request.urlopen(req, timeout=15) as r:
        walk(json.loads(r.read().decode()))
    return found


def ram_free_gb():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    try:
        return float((r.stdout or "0").strip().replace(",", ""))
    except ValueError:
        return -1.0


def gpu_mem():
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
            capture_output=True, text=True, timeout=45)
        parts = (r.stdout or "").strip().replace(",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


def gate(tag):
    ok = True
    try:
        loaded = lm_loaded()
    except Exception as e:
        loaded = f"ERR {e!r}"
    ram = ram_free_gb()
    gpu = gpu_mem()
    print(f"  GATE[{tag}]: LM loaded: {loaded}; RAM free "
          f"{ram:.1f} GB; GPU (ded, shared MB): {gpu}",
          flush=True)
    if loaded or ram <= 8.0 or gpu is None \
            or gpu[1] > 400.0 or gpu[0] > 2500.0:
        ok = False
    print(f"  GATE[{tag}]: {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


def gate_wait(tag, tries=6):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(30)
    return False


# ---------- resolve + download the newest build ----
os.makedirs(ROOT, exist_ok=True)
print("resolving newest lemonade llamacpp-rocm release...",
      flush=True)
rels = http_json(API)
pick = None
for rel in rels:
    assets = {a["name"]: a for a in rel.get("assets", [])}
    zips = [n for n in assets
            if n.startswith("llama-")
            and n.endswith("-windows-rocm-gfx120X-x64.zip")]
    if zips and "checksums.txt" in assets:
        pick = (rel, assets, zips[0])
        break
if not pick:
    print("NO SUITABLE RELEASE FOUND", flush=True)
    print("BATCH2-LEMONADE DONE", flush=True)
    sys.exit(0)
rel, assets, zipname = pick
tag = rel.get("tag_name")
print(f"release tag: {tag}; published: "
      f"{rel.get('published_at')}; asset: {zipname}",
      flush=True)
zippath = os.path.join(ROOT, zipname)
chkpath = os.path.join(ROOT, "checksums.txt")
for name, dest in ((zipname, zippath),
                   ("checksums.txt", chkpath)):
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        print(f"already present: {name} "
              f"({os.path.getsize(dest)} bytes)", flush=True)
        continue
    url = assets[name]["browser_download_url"]
    print(f"downloading {name} from {url}", flush=True)
    t0 = time.time()
    req = urllib.request.Request(
        url, headers={"User-Agent": "joe-link-batch2"})
    with urllib.request.urlopen(req, timeout=120) as r, \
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
with open(chkpath, encoding="utf-8", errors="replace") as f:
    for line in f:
        if zipname in line:
            m = re.search(r"\b([0-9a-fA-F]{64})\b", line)
            if m:
                want = m.group(1).lower()
print("checksums.txt entry for zip:", want, flush=True)
h = hashlib.sha256()
with open(zippath, "rb") as f:
    while True:
        chunk = f.read(1 << 22)
        if not chunk:
            break
        h.update(chunk)
got = h.hexdigest().lower()
print("zip sha256:", got, flush=True)
print("SHA256 MATCH:", want is not None and got == want,
      flush=True)
if want is not None and got != want:
    print("CHECKSUM MISMATCH -- aborting", flush=True)
    print("BATCH2-LEMONADE DONE", flush=True)
    sys.exit(0)

# ---------- extract ---------------------------------
build = os.path.join(ROOT, "build")
bench = None
if os.path.isdir(build):
    for dirpath, _dirs, files in os.walk(build):
        if "llama-bench.exe" in files:
            bench = os.path.join(dirpath, "llama-bench.exe")
            break
if bench is None:
    print("extracting...", flush=True)
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"Expand-Archive -LiteralPath '{zippath}' "
         f"-DestinationPath '{build}' -Force"],
        capture_output=True, text=True, timeout=900)
    print("extract rc:", r.returncode, flush=True)
    for dirpath, _dirs, files in os.walk(build):
        if "llama-bench.exe" in files:
            bench = os.path.join(dirpath, "llama-bench.exe")
            break
print("lemonade llama-bench:", bench, flush=True)
if bench is None:
    print("llama-bench.exe NOT FOUND in tree", flush=True)
    print("BATCH2-LEMONADE DONE", flush=True)
    sys.exit(0)
bdir = os.path.dirname(bench)

# ---------- tree inventory / hipblaslt check --------
top = sorted(os.listdir(bdir))
print("build dir top-level:", top[:40], flush=True)
hb_dirs, hb_files, tens = [], [], 0
for dirpath, dirs, files in os.walk(build):
    for d in dirs:
        if "hipblaslt" in d.lower():
            hb_dirs.append(os.path.relpath(
                os.path.join(dirpath, d), build))
    for fn in files:
        low = fn.lower()
        if "hipblaslt" in low:
            hb_files.append(os.path.relpath(
                os.path.join(dirpath, fn), build))
        if "tensilelibrary" in low:
            tens += 1
print("hipblaslt dirs:", hb_dirs[:10], flush=True)
print("hipblaslt files:", hb_files[:10], flush=True)
print("TensileLibrary-named files:", tens, flush=True)
# the exact thing LM Studio's package lacks:
lazy = []
for dirpath, _dirs, files in os.walk(build):
    for fn in files:
        if "gfx1201" in fn and ("lazy" in fn.lower()
                                or "tensile" in fn.lower()):
            lazy.append(os.path.relpath(
                os.path.join(dirpath, fn), build))
print("gfx1201 tensile/lazy files:", lazy[:15], flush=True)

try:
    r = subprocess.run([bench, "--version"],
                       capture_output=True, text=True,
                       timeout=60, cwd=bdir)
    print("lemonade bench --version:",
          ((r.stdout or "") + (r.stderr or "")).strip()[:300],
          flush=True)
except Exception as e:
    print("version call failed:", repr(e), flush=True)
try:
    r = subprocess.run([bench, "--list-devices"],
                       capture_output=True, text=True,
                       timeout=120, cwd=bdir)
    out = (r.stdout or "") + (r.stderr or "")
    for line in out.splitlines():
        low = line.lower()
        if any(k in low for k in ("device", "radeon",
                                  "rocm", "hip")):
            print("   dev|", line.rstrip()[:200], flush=True)
except Exception as e:
    print("list-devices failed:", repr(e), flush=True)

# ---------- bench, alternating fresh processes ------
BENCH_ARGS = ["-m", Q3, "-ngl", "99", "-fa", "1",
              "-ctk", "q8_0", "-ctv", "q8_0",
              "-p", "512,4096", "-n", "128",
              "-d", "0,8192", "-r", "5"]
TESTS = ["pp512", "pp4096", "tg128", "tg128 @ d8192"]


def parse_rows(out):
    res = {}
    for line in out.splitlines():
        if "|" not in line:
            continue
        fields = [f.strip() for f in line.split("|")]
        for i, f in enumerate(fields):
            if f in TESTS and i + 1 < len(fields):
                m = re.search(r"\d+\.\d+", fields[i + 1])
                if m:
                    res[f] = float(m.group(0))
    return res


def run_bench(exe, cwd, tag):
    for attempt in (1, 2):
        t0 = time.time()
        try:
            r = subprocess.run([exe] + BENCH_ARGS,
                               capture_output=True, text=True,
                               timeout=1500, cwd=cwd)
            out = (r.stdout or "") + (r.stderr or "")
            rc = r.returncode
        except subprocess.TimeoutExpired:
            out, rc = "", -99
        vals = parse_rows(out)
        g = gpu_mem()
        print(f"{tag} attempt {attempt}: rc={rc} vals="
              f"{vals} wall={time.time() - t0:.0f}s "
              f"GPU after={g}", flush=True)
        if attempt == 1 and not vals:
            for line in out.splitlines()[-25:]:
                print("   out|", line.rstrip()[:200],
                      flush=True)
        spilled = g is not None and g[1] > TRIP_SHARED_MB
        if len(vals) >= 3 and not spilled:
            return vals
        print(f"  {tag} attempt {attempt} DISCARDED "
              f"(vals={vals}, spilled={spilled}); rerun",
              flush=True)
        time.sleep(15)
    return vals


if not gate_wait("lemonade-pre"):
    print("GATE NEVER PASSED -- bench aborted", flush=True)
    print("BATCH2-LEMONADE DONE", flush=True)
    sys.exit(0)

pairs = []
for p in range(1, 4):
    lv = run_bench(bench, bdir, f"pair{p} LEMONADE")
    time.sleep(5)
    vv = run_bench(VK_BENCH, VK, f"pair{p} VULKAN")
    pairs.append((lv, vv))
    time.sleep(5)

print("=== alternating bench results (tok/s) ===", flush=True)
for i, (lv, vv) in enumerate(pairs, 1):
    print(f"pair {i}: LEMONADE {lv}", flush=True)
    print(f"pair {i}: VULKAN   {vv}", flush=True)
for label, idx in (("LEMONADE", 0), ("VULKAN", 1)):
    print(f"--- {label} means ---", flush=True)
    for t in TESTS:
        vs = [pr[idx].get(t) for pr in pairs]
        vs = [v for v in vs if v is not None]
        if vs:
            print(f"  {t}: n={len(vs)} mean="
                  f"{sum(vs) / len(vs):.2f} vals={vs}",
                  flush=True)
print("final GPU:", gpu_mem(), "RAM free:",
      ram_free_gb(), flush=True)
print("BATCH2-LEMONADE DONE", flush=True)
