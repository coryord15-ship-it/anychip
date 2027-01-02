# vulkan-vs-rocm-matched.py -- Bob's matched test.
# Is ROCm actually slower than Vulkan at SERVING the Q3,
# or was 143 (server timings, ROCm) vs 200 (llama-bench
# tg128, Vulkan) a measuring-tool artifact? Same file,
# same flags, same battery, server-reported timings only,
# both sides re-run fresh back to back in one session,
# behind the new clean-machine gate.
# ROCm side: LM Studio vendor llama-server (proven route).
# Vulkan side: OFFICIAL ggml-org/llama.cpp release build
# (newest release carrying a win-vulkan-x64 asset),
# downloaded fresh. The fork's server is NOT used.
# Guard: LM Studio empty throughout. Trees killed.
# ASCII only.
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
import zipfile

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
BACKEND = os.path.join(
    USER, ".lmstudio", "extensions", "backends",
    "llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0")
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
ROCM_SERVER = os.path.join(BACKEND, "llama-server.exe")
WORK = r"D:\YourProject\moe-arm2"
VK_DIR = os.path.join(WORK, "vulkan-official")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")
GH_API = "https://api.github.com/repos/ggml-org/llama.cpp"

PROMPTS = [
    ("code",
     "Write a Python function that implements a binary search tree "
     "with insert, delete, and in-order traversal. Include "
     "docstrings and example usage."),
    ("math",
     "Prove that the sum of the first n odd numbers equals n "
     "squared, then compute the sum of the first 500 odd numbers "
     "step by step."),
    ("story",
     "Write the opening of a fantasy story about a lighthouse "
     "keeper who finds a door in the sea caves below the "
     "lighthouse."),
    ("chat",
     "Explain how to change a bicycle tire, then give tips for "
     "avoiding flat tires in the future."),
]

# Clean-machine gate thresholds (idle baselines tonight:
# dedicated ~1340 MB, shared ~75-180 MB, RAM free ~25 GB).
GATE_RAM_MIN_GB = 8.0
GATE_SHARED_MAX_MB = 400.0
GATE_DED_MAX_MB = 2500.0
# Mid-run discard trips (distress run hit shared 13538 MB,
# RAM free 0.2 GB; healthy loaded runs: shared <= 180 MB).
TRIP_SHARED_MB = 1500.0
TRIP_RAM_MIN_GB = 8.0


def http(base, path, payload=None, timeout=30, headers=None):
    url = base + path
    hdrs = dict(headers or {})
    if payload is None:
        req = urllib.request.Request(url, headers=hdrs)
    else:
        hdrs["Content-Type"] = "application/json"
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(), headers=hdrs)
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

    walk(http(LM, "/api/v0/models", timeout=15))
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
    """Clean-machine gate. Returns True only if LM Studio
    is empty, RAM free > 8 GB, and GPU counters are near
    idle baseline. Logs every check."""
    ok = True
    loaded = lm_loaded()
    ram = ram_free_gb()
    gpu = gpu_mem()
    print(f"  GATE[{tag}]: LM loaded: "
          f"{loaded if loaded else '(none)'}; RAM free "
          f"{ram:.1f} GB; GPU (ded, shared MB): {gpu}",
          flush=True)
    if loaded:
        ok = False
    if ram <= GATE_RAM_MIN_GB:
        ok = False
    if gpu is None or gpu[1] > GATE_SHARED_MAX_MB \
            or gpu[0] > GATE_DED_MAX_MB:
        ok = False
    print(f"  GATE[{tag}]: {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


def gate_wait(tag, tries=4):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(20)
    return False


def chat(prompt, max_tokens):
    r = http(BASE, "/v1/chat/completions",
             {"messages": [{"role": "user", "content": prompt}],
              "max_tokens": max_tokens, "temperature": 0},
             timeout=1200)
    return r.get("timings", {}) or {}


def run_side(tag, server_exe, cwd, extra_path):
    """One full side: gate, launch, warmup, 2 battery
    passes, degradation watch. Returns result dict or
    None if the side could not run clean."""
    for attempt in (1, 2):
        print(f"===== SIDE {tag} attempt {attempt} =====",
              flush=True)
        if not gate_wait(f"{tag}-pre"):
            print(f"  SIDE {tag}: GATE NEVER PASSED, "
                  "side aborted", flush=True)
            return None
        ram_before = ram_free_gb()
        logpath = os.path.join(
            TMP, f"matched-{tag}-a{attempt}.log")
        env = dict(os.environ)
        env["PATH"] = (extra_path + os.pathsep
                       + env.get("PATH", ""))
        args = [server_exe, "-m", Q3, "--host", "127.0.0.1",
                "--port", str(PORT), "-c", "16384", "-t", "12",
                "-np", "1", "-ngl", "99", "-fa", "1",
                "-ctk", "q8_0", "-ctv", "q8_0"]
        print("  launch:", " ".join(args), flush=True)
        proc = None
        degraded = False
        result = {"tag": tag, "attempt": attempt,
                  "ram_before": ram_before, "passes": []}
        try:
            lf = open(logpath, "w")
            proc = subprocess.Popen(
                args, stdout=lf, stderr=subprocess.STDOUT,
                env=env, cwd=cwd)
            print("  server pid:", proc.pid, flush=True)
            deadline = time.time() + 420
            healthy = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    print("  SERVER EXITED EARLY, rc:",
                          proc.returncode, flush=True)
                    break
                try:
                    http(BASE, "/health", timeout=5)
                    healthy = True
                    break
                except Exception:
                    time.sleep(4)
            if not healthy:
                print("  NOT HEALTHY within 420s; log tail:",
                      flush=True)
                try:
                    lf.flush()
                    with open(logpath, errors="replace") as f:
                        print(f.read()[-2000:], flush=True)
                except OSError:
                    pass
                return None
            g = gpu_mem()
            result["gpu_loaded"] = g
            result["ram_loaded"] = ram_free_gb()
            print(f"  healthy; GPU loaded: {g}; RAM free "
                  f"{result['ram_loaded']:.1f} GB", flush=True)
            tm = chat(PROMPTS[0][1], 300)
            print(f"  warmup (code, not scored): decode "
                  f"{tm.get('predicted_per_second', 0):.2f} "
                  "tok/s", flush=True)
            for p in (1, 2):
                rows = []
                prow = []
                for name, prompt in PROMPTS:
                    tm = chat(prompt, 300)
                    pps = tm.get("predicted_per_second", 0.0)
                    pn = tm.get("predicted_n", 0)
                    pp = tm.get("prompt_per_second", 0.0)
                    rows.append(pps)
                    prow.append(pp)
                    print(f"  p{p} {name}: decode {pps:.2f} "
                          f"tok/s ({pn} tok), prompt "
                          f"{pp:.1f} tok/s", flush=True)
                    if pps == 0.0:
                        print("  !! timings missing; keys: "
                              f"{sorted(tm.keys())}",
                              flush=True)
                mean = sum(rows) / len(rows)
                pmean = sum(prow) / len(prow)
                result["passes"].append(
                    {"pass": p, "decode": rows,
                     "decode_mean": mean,
                     "prompt": prow, "prompt_mean": pmean})
                print(f"  p{p} BATTERY MEAN: decode "
                      f"{mean:.2f} tok/s, prompt "
                      f"{pmean:.1f} tok/s", flush=True)
                g = gpu_mem()
                ram_now = ram_free_gb()
                print(f"  after p{p}: GPU {g}; RAM free "
                      f"{ram_now:.1f} GB", flush=True)
                if (g is not None and g[1] > TRIP_SHARED_MB) \
                        or ram_now < TRIP_RAM_MIN_GB:
                    degraded = True
                    result["degraded_at"] = p
                    print("  !! MACHINE STATE DEGRADED "
                          "mid-run (shared GPU or RAM "
                          "trip)", flush=True)
                    break
            result["gpu_after"] = gpu_mem()
            result["ram_after"] = ram_free_gb()
        finally:
            if proc is not None:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T",
                     "/F"], capture_output=True, text=True,
                    timeout=30)
                print("  tree killed", flush=True)
            time.sleep(8)
        # interesting server-log lines (device selection)
        try:
            with open(logpath, errors="replace") as f:
                for line in f:
                    low = line.lower()
                    if ("vulkan" in low or "ggml_" in low
                            or "radeon" in low
                            or "device" in low) \
                            and "slot" not in low:
                        print("   |", line.rstrip()[:200],
                              flush=True)
        except OSError:
            pass
        if degraded:
            print(f"  SIDE {tag} attempt {attempt} "
                  "DISCARDED (machine state)", flush=True)
            result["discarded"] = True
            if attempt == 1:
                time.sleep(20)
                continue
            return result
        return result
    return None


def download_vulkan():
    """Resolve the newest official release carrying a
    win-vulkan-x64 asset, download, verify, extract.
    Returns (exe_path, tag, version_text) or
    (None, None, error_str)."""
    hdrs = {"User-Agent": "joe-link-matched-test",
            "Accept": "application/vnd.github+json"}
    print("=== resolve official Vulkan release ===",
          flush=True)
    rels = http("https://api.github.com",
                "/repos/ggml-org/llama.cpp/releases"
                "?per_page=5", timeout=60, headers=hdrs)
    pick = None
    for rel in rels:
        for a in rel.get("assets", []):
            if re.match(r"llama-b\d+-bin-win-vulkan-x64"
                        r"\.zip$", a.get("name", "")):
                pick = (rel, a)
                break
        if pick:
            break
    if not pick:
        return None, None, "no win-vulkan-x64 asset in " \
                           "the 5 newest releases"
    rel, a = pick
    tag = rel.get("tag_name")
    commit = rel.get("target_commitish")
    name = a["name"]
    size = a.get("size")
    digest = a.get("digest") or ""
    url = a["browser_download_url"]
    print(f"  release {tag} (commit {commit}); asset "
          f"{name}; size {size}; digest {digest}",
          flush=True)
    os.makedirs(VK_DIR, exist_ok=True)
    zpath = os.path.join(VK_DIR, name)
    if not (os.path.exists(zpath)
            and os.path.getsize(zpath) == size):
        print(f"  downloading {url}", flush=True)
        req = urllib.request.Request(
            url, headers={"User-Agent":
                          "joe-link-matched-test"})
        with urllib.request.urlopen(req, timeout=900) as r, \
                open(zpath, "wb") as f:
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                f.write(chunk)
    got = os.path.getsize(zpath)
    print(f"  downloaded bytes: {got}", flush=True)
    if got != size:
        return None, tag, f"size mismatch {got} != {size}"
    if digest.startswith("sha256:"):
        h = hashlib.sha256()
        with open(zpath, "rb") as f:
            while True:
                chunk = f.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        ok = h.hexdigest() == digest.split(":", 1)[1]
        print(f"  sha256 verify: {'OK' if ok else 'FAIL'}",
              flush=True)
        if not ok:
            return None, tag, "sha256 mismatch"
    outdir = os.path.join(VK_DIR, tag)
    with zipfile.ZipFile(zpath) as z:
        z.extractall(outdir)
    exe = None
    for dp, dn, fn in os.walk(outdir):
        if "llama-server.exe" in fn:
            exe = os.path.join(dp, "llama-server.exe")
            break
    if not exe:
        return None, tag, "llama-server.exe not in zip"
    print(f"  extracted to {outdir}; exe {exe}", flush=True)
    ver = ""
    try:
        r = subprocess.run([exe, "--version"],
                           capture_output=True, text=True,
                           timeout=60)
        ver = ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as e:
        ver = f"version call failed: {e!r}"
    print(f"  --version: {ver}", flush=True)
    return exe, tag, ver


print("=== guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)",
      flush=True)
if loaded:
    print("ABORT: LM Studio not empty.", flush=True)
    sys.exit(0)

vk_exe, vk_tag, vk_ver = None, None, None
try:
    vk_exe, vk_tag, vk_ver = download_vulkan()
except Exception as e:
    vk_ver = f"download raised: {e!r}"
    print("DOWNLOAD FAILED:", vk_ver, flush=True)
if vk_exe is None:
    print(f"VULKAN SIDE UNAVAILABLE: {vk_ver}", flush=True)

rocm = run_side("rocm", ROCM_SERVER, BACKEND,
                BACKEND + os.pathsep + VENDOR_BIN)
vk = None
if vk_exe is not None:
    vk = run_side("vulkan", vk_exe, os.path.dirname(vk_exe),
                  os.path.dirname(vk_exe))

print("=== final state ===", flush=True)
r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-Process llama-server -ErrorAction "
     "SilentlyContinue | ForEach-Object { $_.Id }"],
    capture_output=True, text=True, timeout=60)
print("llama-server processes left:",
      (r.stdout or "").strip() or "(none)", flush=True)
print("LM loaded:", lm_loaded() or "(none)", flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)

print("=== SUMMARY ===", flush=True)
for res in (rocm, vk):
    if res is None:
        print("  (a side produced no result)", flush=True)
        continue
    means = [p["decode_mean"] for p in res["passes"]]
    pmeans = [p["prompt_mean"] for p in res["passes"]]
    grand = sum(means) / len(means) if means else 0.0
    pgrand = sum(pmeans) / len(pmeans) if pmeans else 0.0
    print(f"  {res['tag']}: pass decode means "
          f"{['%.2f' % m for m in means]} -> GRAND "
          f"{grand:.2f} tok/s; prompt means "
          f"{['%.1f' % m for m in pmeans]} -> "
          f"{pgrand:.1f} tok/s; discarded="
          f"{res.get('discarded', False)}", flush=True)
print(f"  vulkan build: tag={vk_tag} version={vk_ver}",
      flush=True)
print("MATCHED TEST DONE", flush=True)
