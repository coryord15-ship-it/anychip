# lm-fa-fix-apply.py -- Apply Cory's approved LM Studio
# flash-attention fix permanently + investigate whether
# the app exposes FA as a human-visible setting.
# Phase 1 (read-only): search the LM Studio app bundle,
#   backend extension manifests, settings/preset JSONs
#   and the lms CLI help for flashAttention surfaces.
# Phase 2: back up the Q3 concrete config
#   (.bak-20261129), add llm.load.llama.flashAttention
#   = true, change nothing else.
# Phase 3: relaunch LM, clean-machine gate, JIT load,
#   verify the spawned llama-server cmdline carries
#   --flash-attn on, run the 3,652-token battery
#   prompt, record hosted prefill, unload, leave LM
#   running empty. ASCII only.
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
LMS = os.path.join(USER, ".lmstudio")
LMS_EXE = r"C:\Program Files\LM Studio\LM Studio.exe"
LM = "http://127.0.0.1:1298"
LOGDIR = os.path.join(LMS, "server-logs", "2026-11")
DETACHED = 0x00000008 | 0x00000200
MID = "unsloth/qwen3-coder-30b-a3b-instruct"
CFG = os.path.join(
    LMS, ".internal", "user-concrete-model-default-config",
    "unsloth", "Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf.json")
FA_KEY = "llm.load.llama.flashAttention"

PARA = ("The history of the steam engine stretches from "
        "the aeolipile of Hero of Alexandria through the "
        "atmospheric engines of Newcomen and the separate "
        "condenser of James Watt, whose improvements in "
        "efficiency turned a mine pump into the prime mover "
        "of the industrial revolution, driving factories, "
        "locomotives and steamships across the nineteenth "
        "century world. ")
LONG_PROMPT = ("Read the following passage carefully and "
               "then summarise it in one sentence.\n\n"
               + PARA * 55 + "\nSummary:")


def http(path, payload=None, timeout=30):
    url = LM + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def lm_up():
    try:
        http("/v1/models", timeout=5)
        return True
    except Exception:
        return False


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


def kill_lm():
    for image in ("LM Studio.exe", "llama-server.exe"):
        subprocess.run(["taskkill", "/F", "/T", "/IM", image],
                       capture_output=True, text=True,
                       timeout=30)
    for i in range(12):
        if not lm_up():
            break
        time.sleep(5)
    time.sleep(4)
    print("  API up after kill:", lm_up(), flush=True)


def launch_lm():
    exe = LMS_EXE
    if not os.path.exists(exe):
        alt = os.path.join(USER, "AppData", "Local",
                           "Programs", "LM Studio",
                           "LM Studio.exe")
        if os.path.exists(alt):
            exe = alt
    p = subprocess.Popen([exe, "--run-as-service"],
                         creationflags=DETACHED,
                         close_fds=True)
    print(f"  launched LM Studio pid {p.pid}", flush=True)
    for i in range(36):
        if lm_up():
            print(f"  API up after ~{(i + 1) * 5}s",
                  flush=True)
            return True
        time.sleep(5)
    print("  API never came up", flush=True)
    return False


def log_snapshot():
    snap = {}
    for p in glob.glob(os.path.join(LOGDIR, "*.log")):
        try:
            snap[p] = os.path.getsize(p)
        except OSError:
            pass
    return snap


def log_delta(snap):
    out = []
    for p in sorted(glob.glob(os.path.join(LOGDIR, "*.log"))):
        off = snap.get(p, 0)
        try:
            with open(p, "r", errors="replace") as f:
                f.seek(off)
                out.append(f.read())
        except OSError:
            pass
    return "\n".join(out)


def server_cmdline():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | Where-Object { "
         "$_.Name -eq 'llama-server.exe' } | "
         "ForEach-Object { $_.CommandLine }"],
        capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


# ---------------- Phase 1: UI surface hunt ----------------

TOKENS = [b"flashAttention", b"Flash Attention",
          b"flash-attention", b"flashAttn"]


def clean_ctx(raw):
    txt = raw.decode("utf-8", errors="replace")
    txt = re.sub(r"[^\x20-\x7e]+", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def scan_file(path, max_hits=14):
    """Chunked byte scan for TOKENS; returns hit list."""
    hits = []
    try:
        size = os.path.getsize(path)
    except OSError:
        return hits
    if size > 2_500_000_000:
        return hits
    chunk = 4 * 1024 * 1024
    overlap = 1024
    prev = b""
    off = 0
    try:
        with open(path, "rb") as f:
            while True:
                buf = f.read(chunk)
                if not buf:
                    break
                data = prev + buf
                base = off - len(prev)
                for tok in TOKENS:
                    start = 0
                    while True:
                        i = data.find(tok, start)
                        if i < 0:
                            break
                        lo = max(0, i - 420)
                        hi = min(len(data), i + len(tok) + 420)
                        hits.append(
                            (tok.decode(), base + i,
                             clean_ctx(data[lo:hi])))
                        if len(hits) >= max_hits:
                            return hits
                        start = i + 1
                prev = data[-overlap:]
                off += len(buf)
    except OSError as e:
        print(f"    (scan failed {path}: {e})", flush=True)
    return hits


print("=== PHASE 1: is flash attention a visible "
      "setting? ===", flush=True)
install_dirs = [r"C:\Program Files\LM Studio",
                os.path.join(USER, "AppData", "Local",
                             "Programs", "LM Studio")]
for d in install_dirs:
    print(f"install dir {d}: exists={os.path.exists(d)}",
          flush=True)
    res = os.path.join(d, "resources")
    if os.path.isdir(res):
        for name in sorted(os.listdir(res)):
            p = os.path.join(res, name)
            if os.path.isfile(p):
                print(f"  resources file: {name} "
                      f"({os.path.getsize(p)} bytes)",
                      flush=True)

scan_targets = []
for d in install_dirs:
    res = os.path.join(d, "resources")
    if os.path.isdir(res):
        for pat in ("*.asar", "*.js", "*.json"):
            scan_targets += glob.glob(os.path.join(res, pat))
        for sub in sorted(os.listdir(res)):
            sp = os.path.join(res, sub)
            if os.path.isdir(sp):
                for pat in ("*.js", "*.json"):
                    scan_targets += glob.glob(
                        os.path.join(sp, "**", pat),
                        recursive=True)
for t in sorted(set(scan_targets)):
    hits = scan_file(t)
    print(f"SCAN {t}: {len(hits)} hits", flush=True)
    for tok, off, ctx in hits:
        print(f"  [{tok} @ {off}] ...{ctx}...", flush=True)

print("\n-- backend extension manifests / settings "
      "JSONs under .lmstudio --", flush=True)
json_hits = 0
for root_glob in (os.path.join(LMS, "extensions", "**",
                               "*.json"),
                  os.path.join(LMS, ".internal", "**",
                               "*.json"),
                  os.path.join(LMS, "*.json")):
    for p in glob.glob(root_glob, recursive=True):
        try:
            with open(p, errors="replace") as f:
                txt = f.read()
        except OSError:
            continue
        if "flash" in txt.lower():
            json_hits += 1
            print(f"  JSON with 'flash': {p}", flush=True)
            for ln in txt.splitlines():
                if "flash" in ln.lower():
                    print("    ", ln.strip()[:300],
                          flush=True)
print(f"  total JSON files mentioning flash: "
      f"{json_hits}", flush=True)

print("\n-- lms CLI surfaces --", flush=True)
lms = os.path.join(LMS, "bin", "lms.exe")
print("lms.exe exists:", os.path.exists(lms), flush=True)
if os.path.exists(lms):
    for args in (["load", "--help"], ["--help"]):
        try:
            r = subprocess.run([lms] + args,
                               capture_output=True, text=True,
                               timeout=60)
            out = (r.stdout or "") + (r.stderr or "")
            fl = [ln for ln in out.splitlines()
                  if "flash" in ln.lower()]
            print(f"$ lms {' '.join(args)}: {len(out)} "
                  f"chars; flash lines: {fl}", flush=True)
            if args == ["load", "--help"]:
                print("  full load help:", flush=True)
                for ln in out.splitlines()[:60]:
                    print("   ", ln[:200], flush=True)
        except Exception as e:
            print(f"$ lms {' '.join(args)} failed: {e}",
                  flush=True)

# ---------------- Phase 2: backup + apply ----------------

print("\n=== PHASE 2: backup + apply the fix ===",
      flush=True)
with open(CFG, errors="replace") as f:
    orig_text = f.read()
cfg = json.loads(orig_text)
fields_before = {fld["key"]: fld["value"]
                 for fld in cfg.get("load", {})
                 .get("fields", [])}
print("config path:", CFG, flush=True)
print("fields BEFORE:", json.dumps(fields_before),
      flush=True)
print("FA field present before:", FA_KEY in fields_before,
      flush=True)

bak = CFG + ".bak-20261129"
n = 2
while os.path.exists(bak):
    bak = CFG + f".bak-20261129-{n}"
    n += 1
shutil.copy2(CFG, bak)
with open(bak, errors="replace") as f:
    bak_text = f.read()
print("backup written:", bak, flush=True)
print("backup byte-identical to original:",
      bak_text == orig_text, flush=True)

if fields_before.get(FA_KEY) is True:
    print("FA field already true -- nothing to change",
          flush=True)
else:
    fields = [fld for fld in cfg["load"]["fields"]
              if fld.get("key") != FA_KEY]
    fields.append({"key": FA_KEY, "value": True})
    cfg["load"]["fields"] = fields
    with open(CFG, "w") as f:
        json.dump(cfg, f, indent=2)
    print("config rewritten with FA field added",
          flush=True)

with open(CFG, errors="replace") as f:
    new_cfg = json.load(f)
fields_after = {fld["key"]: fld["value"]
                for fld in new_cfg.get("load", {})
                .get("fields", [])}
print("fields AFTER:", json.dumps(fields_after),
      flush=True)
added = {k: v for k, v in fields_after.items()
         if fields_before.get(k) != v}
removed = {k: v for k, v in fields_before.items()
           if k not in fields_after}
print("DIFF added/changed:", json.dumps(added),
      "removed:", json.dumps(removed), flush=True)

# ---------------- Phase 3: verify ----------------

print("\n=== PHASE 3: verify (gate -> load -> run) ===",
      flush=True)
kill_lm()
if not launch_lm():
    print("VERIFY ABORTED: LM did not relaunch",
          flush=True)
    print("LM-FA-FIX-APPLY DONE (partial)", flush=True)
    sys.exit(0)

ok_gate = False
for i in range(6):
    try:
        loaded = lm_loaded()
    except Exception as e:
        loaded = [f"(api error: {e})"]
    ram = ram_free_gb()
    gpu = gpu_mem()
    ok_gate = (not loaded or loaded == ["(none)"]) \
        and not (loaded and not str(loaded[0]).startswith("(")) \
        and ram > 8.0 and gpu is not None \
        and gpu[1] <= 400.0 and gpu[0] <= 2500.0
    print(f"  GATE#{i + 1}: loaded={loaded or '(none)'} "
          f"RAM {ram:.1f} GB GPU {gpu} -> "
          f"{'PASS' if ok_gate else 'FAIL'}", flush=True)
    if ok_gate:
        break
    time.sleep(20)

res = {}
if ok_gate:
    snap = log_snapshot()
    try:
        t0 = time.time()
        http("/v1/chat/completions",
             {"model": MID,
              "messages": [{"role": "user",
                            "content": "Say OK."}],
              "max_tokens": 4, "temperature": 0},
             timeout=1200)
        print(f"  JIT load OK: {time.time() - t0:.1f}s",
              flush=True)
    except Exception as e:
        print("  JIT LOAD FAILED:", e, flush=True)
    cmd = server_cmdline()
    print("  CMDLINE:", cmd[:1500], flush=True)
    m = re.search(r"--flash-attn[= ](\S+)", cmd)
    res["flash_attn_spawn"] = m.group(1) if m else "(absent)"
    print("  SPAWNED flash-attn:", res["flash_attn_spawn"],
          flush=True)
    print("  GPU loaded-idle:", gpu_mem(),
          "RAM free:", ram_free_gb(), flush=True)
    try:
        resp = http("/v1/chat/completions",
                    {"model": MID,
                     "messages": [{"role": "user",
                                   "content": LONG_PROMPT}],
                     "max_tokens": 300, "temperature": 0},
                    timeout=1200)
        print(f"  long prompt usage={resp.get('usage', {})}",
              flush=True)
    except Exception as e:
        print("  LONG PROMPT FAILED:", e, flush=True)
    time.sleep(3)
    delta = log_delta(snap)
    pe = list(re.finditer(
        r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) "
        r"tokens \(.*?([\d.]+) tokens per second\)", delta))
    best = None
    for mm in pe:
        if 3500 <= int(mm.group(2)) <= 3800:
            best = mm
    if best is None and pe:
        best = pe[-1]
    if best:
        res["prefill_tok_s"] = float(best.group(3))
        res["prefill_tokens"] = int(best.group(2))
        res["prefill_ms"] = float(best.group(1))
    ev = list(re.finditer(
        r"(?<!prompt )eval time\s*=\s*([\d.]+) ms /\s*(\d+) "
        r"tokens \(.*?([\d.]+) tokens per second\)", delta))
    if best and ev:
        after = [mm for mm in ev
                 if mm.start() > best.start()]
        if after:
            res["decode_tok_s"] = float(after[0].group(3))
            res["decode_tokens"] = int(after[0].group(2))
    print("  TIMINGS:", json.dumps(res), flush=True)
else:
    print("  GATE FAILED -- verification skipped",
          flush=True)

print("\n=== unload + final state ===", flush=True)
unloaded = False
if os.path.exists(lms):
    for args in (["unload", "--all"], ["unload", MID]):
        try:
            r = subprocess.run([lms] + args,
                               capture_output=True, text=True,
                               timeout=120)
            print(f"$ lms {' '.join(args)} -> rc={r.returncode} "
                  f"{((r.stdout or '') + (r.stderr or '')).strip()[:200]}",
                  flush=True)
        except Exception as e:
            print(f"$ lms {' '.join(args)} failed: {e}",
                  flush=True)
        time.sleep(3)
        try:
            if not lm_loaded():
                unloaded = True
                break
        except Exception:
            pass
if not unloaded:
    try:
        http("/api/v1/models/unload", {"id": MID},
             timeout=60)
        time.sleep(3)
        unloaded = not lm_loaded()
        print("  API unload tried; loaded now:",
              lm_loaded() or "(none)", flush=True)
    except Exception as e:
        print("  API unload failed:", e, flush=True)
if not unloaded:
    print("  falling back to kill+relaunch", flush=True)
    kill_lm()
    launch_lm()

try:
    print("LM loaded (must be none):",
          lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", e, flush=True)
r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-CimInstance Win32_Process | Where-Object { "
     "$_.Name -eq 'llama-server.exe' } | ForEach-Object "
     "{ $_.ProcessId }"],
    capture_output=True, text=True, timeout=60)
print("llama-server processes (must be none):",
      (r.stdout or "").strip() or "(none)", flush=True)
print("GPU final:", gpu_mem(), "RAM free:",
      ram_free_gb(), flush=True)
with open(CFG, errors="replace") as f:
    final_cfg = json.load(f)
final_fields = {fld["key"]: fld["value"]
                for fld in final_cfg.get("load", {})
                .get("fields", [])}
print("FINAL config fields:", json.dumps(final_fields),
      flush=True)
print("FINAL FA field:", final_fields.get(FA_KEY),
      flush=True)
print("SUMMARY:", json.dumps(res), flush=True)
print("LM-FA-FIX-APPLY DONE", flush=True)
