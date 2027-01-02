# lm-anomaly-vulkan.py -- LM anomaly hunt, Task 3:
# host the Q3 on LM Studio's VULKAN runtime and run
# the same 3,652-token prompt. Separates "LM Studio
# hosting" from "ROCm backend": if hosted-Vulkan
# prefills fast, the anomaly lives in LM's ROCm
# spawn defaults, not in the hosting layer itself.
# Route: lms runtime select (the app's own engine
# selection). Current selection (ROCm 2.83.0) is
# recorded first and RESTORED at the end no matter
# what (try/finally), then verified via runtime ls.
# Q3 concrete config is used AS FOUND (the restored
# original: ctx 16384, threads 12, offload 1.0, no
# flashAttention field). Gate before the load.
# ASCII only.
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
LMS_EXE = r"C:\Program Files\LM Studio\LM Studio.exe"
LMS_CLI = os.path.join(USER, ".lmstudio", "bin", "lms.exe")
LM = "http://127.0.0.1:1298"
LOGDIR = os.path.join(USER, ".lmstudio", "server-logs",
                      "2026-11")
DETACHED = 0x00000008 | 0x00000200
MID = "unsloth/qwen3-coder-30b-a3b-instruct"
VK_ENGINE = "llama.cpp-win-x86_64-vulkan-avx2@2.73.0"
ROCM_ENGINE = "llama.cpp-win-x86_64-amd-rocm-avx2@2.83.0"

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
BATTERY = ("Write a Python function that implements a "
           "binary search tree with insert, delete, and "
           "in-order traversal. Include docstrings and "
           "example usage.")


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


def lm_up():
    try:
        http(LM, "/v1/models", timeout=5)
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

    walk(http(LM, "/api/v0/models"))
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


class Sampler:
    def __init__(self):
        self.peak_ded = 0.0
        self.peak_shr = 0.0
        self.n = 0
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._run,
                                   daemon=True)

    def _run(self):
        while not self.stop.is_set():
            m = gpu_mem()
            if m:
                self.n += 1
                self.peak_ded = max(self.peak_ded, m[0])
                self.peak_shr = max(self.peak_shr, m[1])
            self.stop.wait(0.5)

    def start(self):
        self.th.start()

    def halt(self):
        self.stop.set()
        self.th.join(timeout=10)
        return (self.peak_ded, self.peak_shr, self.n)


def gate(tag):
    try:
        loaded = lm_loaded()
    except Exception as e:
        print(f"  GATE[{tag}]: LM api error {e}", flush=True)
        return False
    ram = ram_free_gb()
    gpu = gpu_mem()
    ok = (not loaded and ram > 8.0 and gpu is not None
          and gpu[1] <= 400.0 and gpu[0] <= 2500.0)
    print(f"  GATE[{tag}]: loaded={loaded or '(none)'} "
          f"RAM {ram:.1f} GB GPU {gpu} -> "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def gate_wait(tag, tries=6):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(20)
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


def all_timing_pairs(text):
    events = []
    for m in re.finditer(
            r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) "
            r"tokens \(.*?([\d.]+) tokens per second\)",
            text):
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
    p = subprocess.Popen([LMS_EXE, "--run-as-service"],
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


def server_cmdline():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | Where-Object { "
         "$_.Name -eq 'llama-server.exe' } | "
         "ForEach-Object { $_.CommandLine }"],
        capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


def lms(args, timeout=180):
    r = subprocess.run([LMS_CLI] + args,
                       capture_output=True, text=True,
                       timeout=timeout)
    out = ((r.stdout or "") + (r.stderr or "")).strip()
    print(f"$ lms {' '.join(args)} -> rc={r.returncode}",
          flush=True)
    print("  ", out[:1500], flush=True)
    return out


result = {"tag": "VK-hosted"}
print("=== runtime select help + current state ===",
      flush=True)
lms(["runtime", "select", "--help"])
lms(["runtime", "ls"])

try:
    print("\n=== select Vulkan engine ===", flush=True)
    lms(["runtime", "select", VK_ENGINE])
    kill_lm()
    launch_lm()
    if gate_wait("vk-pre"):
        snap = log_snapshot()
        try:
            t0 = time.time()
            http(LM, "/v1/chat/completions",
                 {"model": MID,
                  "messages": [{"role": "user",
                                "content": "Say OK."}],
                  "max_tokens": 4, "temperature": 0},
                 timeout=1200)
            print(f"  JIT load OK: {time.time() - t0:.1f}s",
                  flush=True)
            result["load_ok"] = True
        except Exception as e:
            print("  JIT LOAD FAILED:", e, flush=True)
            result["error"] = str(e)
        if result.get("load_ok"):
            result["cmdline"] = server_cmdline()
            print("  CMDLINE:", result["cmdline"][:1500],
                  flush=True)
            result["loaded_idle_gpu"] = gpu_mem()
            print(f"  GPU loaded-idle: "
                  f"{result['loaded_idle_gpu']}; RAM free "
                  f"{ram_free_gb():.1f} GB", flush=True)
            smp = Sampler()
            smp.start()
            for label, prompt in (("LONG", LONG_PROMPT),
                                  ("BATTERY", BATTERY)):
                try:
                    r = http(LM, "/v1/chat/completions",
                             {"model": MID,
                              "messages": [{"role": "user",
                                            "content": prompt}],
                              "max_tokens": 300,
                              "temperature": 0},
                             timeout=1200)
                    print(f"  {label}: usage="
                          f"{r.get('usage', {})}", flush=True)
                except Exception as e:
                    print(f"  {label} FAILED: {e}",
                          flush=True)
                time.sleep(2)
            result["peak_gpu"] = smp.halt()
            time.sleep(3)
            result["pairs"] = all_timing_pairs(
                log_delta(snap))
            print("  pairs:", result["pairs"], flush=True)
            print(f"  GPU peak: {result['peak_gpu']}",
                  flush=True)
    else:
        result["error"] = "gate failed"
finally:
    print("\n=== RESTORE ROCm selection ===", flush=True)
    lms(["runtime", "select", ROCM_ENGINE])
    kill_lm()
    launch_lm()
    lms(["runtime", "ls"])
    try:
        print("LM loaded (must be none):",
              lm_loaded() or "(none)", flush=True)
    except Exception as e:
        print("LM check failed:", e, flush=True)
    print("GPU final:", gpu_mem(), "RAM free:",
          ram_free_gb(), flush=True)

print("\n=== SUMMARY ===", flush=True)
print("VK-HOSTED:", result, flush=True)
print("LM-ANOMALY-VULKAN DONE", flush=True)
