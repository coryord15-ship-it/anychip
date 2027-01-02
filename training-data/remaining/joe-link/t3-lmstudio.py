# t3-lmstudio.py -- Bob batch #17, T3: does LM
# Studio still pick the right GPU now that the
# iGPU is enabled?
# - Verify NO model loaded before the JIT load
#   (Cory's rule: loading on top of a preload
#   OOMs the PC). Abort if anything is loaded.
# - Record `lms runtime ls` (ROCm must be the
#   selected runtime, as restored by N8).
# - JIT-load the Q3 (chat 'Say OK.'), capture the
#   spawned llama-server command line verbatim +
#   the server log's device lines (which GPU the
#   ROCm backend enumerated and used).
# - One battery prompt (the matched 'code'
#   prompt, temp 0, 300 tok): decode ~143?
# - Unload --all, verify empty, leave LM Studio
#   running empty on the ROCm runtime.
# ASCII only.
import glob
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
LMS = os.path.join(USER, ".lmstudio")
LMS_CLI = os.path.join(LMS, "bin", "lms.exe")
LM = "http://127.0.0.1:1298"
LOGROOT = os.path.join(LMS, "server-logs")
MID = "unsloth/qwen3-coder-30b-a3b-instruct"
CODE_PROMPT = (
    "Write a Python function that implements a binary "
    "search tree with insert, delete, and in-order "
    "traversal. Include docstrings and example usage.")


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


def ps(cmd, timeout=60):
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        cmd], capture_output=True, text=True,
                       timeout=timeout)
    return (r.stdout or "").strip()


def ram_free_gb():
    out = ps("(Get-CimInstance Win32_OperatingSystem) | "
             "ForEach-Object { '{0:N1}' -f "
             "($_.FreePhysicalMemory/1MB) }")
    try:
        return float(out.splitlines()[-1].replace(",", ""))
    except Exception:
        return -1.0


def gpu_mem():
    try:
        out = ps("$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
                 "Dedicated Usage').CounterSamples | "
                 "Measure-Object -Property CookedValue -Sum; "
                 "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
                 "Shared Usage').CounterSamples | "
                 "Measure-Object -Property CookedValue -Sum; "
                 "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)",
                 timeout=45)
        parts = out.replace(",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


def gpu_per_instance():
    return ps(
        "(Get-Counter '\\GPU Adapter Memory(*)\\"
        "Dedicated Usage').CounterSamples | "
        "ForEach-Object { 'DED ' + $_.InstanceName + ' = ' + "
        "[math]::Round($_.CookedValue/1MB,1) }; "
        "(Get-Counter '\\GPU Adapter Memory(*)\\"
        "Shared Usage').CounterSamples | "
        "ForEach-Object { 'SHR ' + $_.InstanceName + ' = ' + "
        "[math]::Round($_.CookedValue/1MB,1) }", timeout=60)


def lms(args, timeout=180):
    r = subprocess.run([LMS_CLI] + args, capture_output=True,
                       text=True, timeout=timeout)
    out = ((r.stdout or "") + (r.stderr or "")).strip()
    print(f"$ lms {' '.join(args)} -> rc={r.returncode}",
          flush=True)
    print("  ", out[:1500], flush=True)
    return out


def server_cmdline():
    return ps("Get-CimInstance Win32_Process | "
              "Where-Object { $_.Name -eq 'llama-server.exe' } "
              "| ForEach-Object { $_.CommandLine }")


def log_files():
    out = []
    for d in glob.glob(os.path.join(LOGROOT, "*")):
        out.extend(glob.glob(os.path.join(d, "*.log")))
    return sorted(out)


def log_snapshot():
    snap = {}
    for p in log_files():
        try:
            snap[p] = os.path.getsize(p)
        except OSError:
            pass
    return snap


def log_delta(snap):
    out = []
    for p in log_files():
        off = snap.get(p, 0)
        try:
            with open(p, "r", errors="replace") as f:
                f.seek(off)
                out.append(f.read())
        except OSError:
            pass
    return "\n".join(out)


def device_lines(text, limit=40):
    hits = []
    for ln in text.splitlines():
        low = ln.lower()
        if any(k in low for k in ("device", "radeon", "gfx",
                                  "rocm", "hip", "vulkan")):
            hits.append(ln.strip()[:220])
    return hits[:limit]


def timing_pairs(text):
    events = []
    for m in re.finditer(
            r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) "
            r"tokens \(.*?([\d.]+) tokens per second\)", text):
        events.append((m.start(), "PE", int(m.group(2)),
                       float(m.group(3))))
    for m in re.finditer(
            r"(?<!prompt )eval time\s*=\s*([\d.]+) ms /\s*"
            r"(\d+) tokens \(.*?([\d.]+) tokens per "
            r"second\)", text):
        events.append((m.start(), "EV", int(m.group(2)),
                       float(m.group(3))))
    events.sort()
    pairs = []
    cur = None
    for _, kind, n, rate in events:
        if kind == "PE":
            cur = {"prompt_tokens": n, "prefill_tok_s": rate}
            pairs.append(cur)
        elif cur is not None:
            cur["decode_tokens"] = n
            cur["decode_tok_s"] = rate
            cur = None
    return pairs


def chat(prompt, max_tokens=300, timeout=1200):
    return http("/v1/chat/completions",
                {"model": MID,
                 "messages": [{"role": "user",
                               "content": prompt}],
                 "max_tokens": max_tokens, "temperature": 0},
                timeout=timeout)


RES = {}
print("=== as-found ===", flush=True)
print("LM API up:", lm_up(), flush=True)
RES["runtime_ls_before"] = lms(["runtime", "ls"])

print("\n=== GATE (T3) ===", flush=True)
loaded0 = lm_loaded() if lm_up() else "API DOWN"
ram0 = ram_free_gb()
gpu0 = gpu_mem()
print(f"LM loaded: {loaded0}; RAM free {ram0:.1f} GB; "
      f"GPU agg {gpu0}", flush=True)
print("GPU per-instance (idle):", flush=True)
print(gpu_per_instance(), flush=True)
gate_ok = (loaded0 == [] and ram0 > 8.0)
print("GATE T3:", "PASS" if gate_ok else "FAIL", flush=True)
RES["gate"] = {"loaded": loaded0, "ram_free_gb": ram0,
               "gpu_agg": gpu0, "pass": gate_ok}

if not gate_ok:
    print("ABORT: gate failed (LM not empty or RAM low). "
          "Nothing loaded.", flush=True)
else:
    snap = log_snapshot()
    try:
        t0 = time.time()
        chat("Say OK.", max_tokens=4)
        RES["load_s"] = round(time.time() - t0, 1)
        print(f"JIT load OK in {RES['load_s']}s", flush=True)
        RES["load_ok"] = True
    except Exception as e:
        print("JIT LOAD FAILED:", repr(e), flush=True)
        RES["load_ok"] = False
    if RES.get("load_ok"):
        time.sleep(2)
        RES["loaded_now"] = lm_loaded()
        print("loaded now:", RES["loaded_now"], flush=True)
        cmdl = server_cmdline()
        RES["cmdline"] = cmdl
        print("SPAWNED CMDLINE:", cmdl[:1800], flush=True)
        RES["backend_folder"] = (
            "amd-rocm" if "amd-rocm" in cmdl else
            "vulkan" if "vulkan" in cmdl else "UNKNOWN")
        print("backend folder:", RES["backend_folder"],
              flush=True)
        delta = log_delta(snap)
        RES["load_device_lines"] = device_lines(delta)
        print("--- server log device lines (load) ---",
              flush=True)
        for ln in RES["load_device_lines"]:
            print("  log|", ln, flush=True)
        print("GPU per-instance (loaded):", flush=True)
        print(gpu_per_instance(), flush=True)
        RES["gpu_loaded_agg"] = gpu_mem()
        print("GPU agg (loaded):", RES["gpu_loaded_agg"],
              flush=True)

        snap2 = log_snapshot()
        r = chat(CODE_PROMPT)
        time.sleep(2)
        pairs = timing_pairs(log_delta(snap2))
        tm = r.get("timings") or {}
        RES["battery_resp_timings"] = tm
        RES["battery_log_pairs"] = pairs
        dec = tm.get("predicted_per_second") or (
            pairs[-1].get("decode_tok_s") if pairs else None)
        RES["battery_decode"] = dec
        print(f"BATTERY code prompt: resp decode "
              f"{tm.get('predicted_per_second')}; log pairs "
              f"{pairs}; decode used: {dec}", flush=True)

    print("\n=== unload ===", flush=True)
    lms(["unload", "--all"])
    time.sleep(3)
    try:
        left = lm_loaded()
    except Exception as e:
        left = f"ERR {e!r}"
    print("loaded after unload:", left or "(none)", flush=True)
    RES["empty_after_unload"] = (left == [])

print("\n=== final state ===", flush=True)
RES["runtime_ls_end"] = lms(["runtime", "ls"])
try:
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
    RES["lm_empty_end"] = (lm_loaded() == [])
except Exception as e:
    print("LM check failed:", repr(e), flush=True)
srv = ps("Get-Process llama-server -ErrorAction "
         "SilentlyContinue | ForEach-Object { $_.Id }")
print("llama-server processes left:", srv or "(none)",
      flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU agg:", gpu_mem(), flush=True)
print("SUMMARY_JSON:", json.dumps(RES), flush=True)
print("T3 LMSTUDIO DONE", flush=True)
