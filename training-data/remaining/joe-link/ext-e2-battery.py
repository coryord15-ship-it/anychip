# ext-e2-battery.py -- Extension E2 item 1: Lemonade
# b1391 llama-server on the matched-test battery,
# EXACTLY replicating VULKAN-VS-ROCM-MATCHED-RESULTS.md:
# same model, same flags, same 4 prompts, temp 0,
# 300 max tokens, one unscored warmup (code), two
# scored passes, server-reported timings only,
# clean-machine gate, fresh server.
# Guard: LM Studio empty throughout. Tree killed.
# ASCII only.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BUILD = r"D:\YourProject\moe-arm2\lemonade-b1391\build"
SERVER = os.path.join(BUILD, "llama-server.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")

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

GATE_RAM_MIN_GB = 8.0
GATE_SHARED_MAX_MB = 400.0
GATE_DED_MAX_MB = 2500.0
TRIP_SHARED_MB = 1500.0
TRIP_RAM_MIN_GB = 8.0


def http(base, path, payload=None, timeout=30):
    url = base + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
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


def run_side(tag):
    for attempt in (1, 2):
        print(f"===== SIDE {tag} attempt {attempt} =====",
              flush=True)
        if not gate_wait(f"{tag}-pre"):
            print(f"  SIDE {tag}: GATE NEVER PASSED, "
                  "side aborted", flush=True)
            return None
        ram_before = ram_free_gb()
        logpath = os.path.join(
            TMP, f"e2-battery-{tag}-a{attempt}.log")
        env = dict(os.environ)
        env["PATH"] = (BUILD + os.pathsep
                       + env.get("PATH", ""))
        args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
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
                env=env, cwd=BUILD)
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
                        print(f.read()[-3000:], flush=True)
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
            result["warmup"] = tm.get(
                "predicted_per_second", 0.0)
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
        try:
            with open(logpath, errors="replace") as f:
                for line in f:
                    low = line.lower()
                    if ("rocm" in low or "ggml_" in low
                            or "radeon" in low
                            or "hip" in low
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


print("=== guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)",
      flush=True)
if loaded:
    print("ABORT: LM Studio not empty.", flush=True)
    sys.exit(0)

res = run_side("lemonade")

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
if res is None:
    print("  lemonade: NO RESULT", flush=True)
else:
    means = [p["decode_mean"] for p in res["passes"]]
    pmeans = [p["prompt_mean"] for p in res["passes"]]
    grand = sum(means) / len(means) if means else 0.0
    pgrand = sum(pmeans) / len(pmeans) if pmeans else 0.0
    print(f"  lemonade: warmup "
          f"{res.get('warmup', 0):.2f}; pass decode means "
          f"{['%.2f' % m for m in means]} -> GRAND "
          f"{grand:.2f} tok/s; prompt means "
          f"{['%.1f' % m for m in pmeans]} -> "
          f"{pgrand:.1f} tok/s; discarded="
          f"{res.get('discarded', False)}", flush=True)
print("E2 BATTERY DONE", flush=True)
