# lm-anomaly-pair.py -- LM anomaly hunt, Task 1:
# fresh matched pair on the ~3,652-token steam prompt.
#   (a) HOSTED: LM Studio serves the Q3 via its API
#       (concrete config as found: ctx 16384, threads
#       12, offloadRatio 1.0). Records prefill + decode
#       from the server log, GPU ded/shared DURING the
#       run (sampler thread), plus process forensics
#       (is there a llama-server.exe child? its exact
#       command line?) and the engine init lines.
#   (b) STANDALONE: vendor llama-server, same prompt,
#       same settings class (-fa 1 -ctk q8_0 -ctv q8_0
#       -c 16384 -t 12 -np 1 -ngl 99), timings from the
#       response block, same memory sampling, same
#       init-line capture from its own log.
# Clean-machine gate before each arm. LM Studio is
# killed between arms (Batch 1 pattern) and relaunched
# NORMALLY at the end, verified empty. ASCII only.
import glob
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
LMS_EXE = r"C:\Program Files\LM Studio\LM Studio.exe"
LM = "http://127.0.0.1:1298"
LOGDIR = os.path.join(USER, ".lmstudio", "server-logs",
                      "2026-11")
DETACHED = 0x00000008 | 0x00000200
MID = "unsloth/qwen3-coder-30b-a3b-instruct"
BACKEND = os.path.join(
    USER, ".lmstudio", "extensions", "backends",
    "llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0")
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
SERVER = os.path.join(BACKEND, "llama-server.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")
TRIP_SHARED_MB = 1500.0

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
        self.samples = []
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._run,
                                   daemon=True)

    def _run(self):
        while not self.stop.is_set():
            m = gpu_mem()
            if m:
                self.samples.append(m)
                self.peak_ded = max(self.peak_ded, m[0])
                self.peak_shr = max(self.peak_shr, m[1])
            self.stop.wait(0.5)

    def start(self):
        self.th.start()

    def halt(self):
        self.stop.set()
        self.th.join(timeout=10)
        return (self.peak_ded, self.peak_shr, len(self.samples))


def gate(tag, need_lm):
    ok = True
    loaded = []
    if need_lm:
        try:
            loaded = lm_loaded()
        except Exception as e:
            print(f"  GATE[{tag}]: LM api error {e}",
                  flush=True)
            return False
    ram = ram_free_gb()
    gpu = gpu_mem()
    print(f"  GATE[{tag}]: LM loaded: "
          f"{loaded if loaded else '(none)'}; RAM free "
          f"{ram:.1f} GB; GPU (ded, shared MB): {gpu}",
          flush=True)
    if loaded or ram <= 8.0 or gpu is None \
            or gpu[1] > 400.0 or gpu[0] > 2500.0:
        ok = False
    print(f"  GATE[{tag}]: {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


def gate_wait(tag, need_lm, tries=6):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}", need_lm):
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


INIT_KEYS = ("llama_context", "llama_kv", "kv_cache",
             "flash", "cache_type", "n_batch", "n_ubatch",
             "batch", "graph", "sched", "buffer", "offload",
             "n_gpu", "threads", "mmap", "fit_params",
             "type_k", "type_v", "kv self", "compute buffer",
             "model buffer", "output buffer")


def print_init_lines(text, tag, cap=90):
    lines = [ln for ln in text.splitlines()
             if any(k in ln.lower() for k in INIT_KEYS)
             and "max_context_length" not in ln]
    print(f"  [{tag}] init-ish lines: {len(lines)}; "
          f"first {cap}:", flush=True)
    for ln in lines[:cap]:
        print("   I:", ln.strip()[:230], flush=True)


def parse_timings(text):
    """Return (prefill_tok_s, prefill_tokens, decode_tok_s,
    decode_tokens) from llama.cpp timing lines, picking
    the prompt-eval line with ~3652 tokens and the eval
    line that follows it."""
    pe = list(re.finditer(
        r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) "
        r"tokens \(.*?([\d.]+) tokens per second\)", text))
    ev = list(re.finditer(
        r"(?<!prompt )eval time\s*=\s*([\d.]+) ms /\s*(\d+) "
        r"tokens \(.*?([\d.]+) tokens per second\)", text))
    best = None
    for m in pe:
        n = int(m.group(2))
        if 3500 <= n <= 3800:
            best = m
    if best is None and pe:
        best = pe[-1]
    if best is None:
        return None
    res = {"prefill_tok_s": float(best.group(3)),
           "prefill_tokens": int(best.group(2)),
           "prefill_ms": float(best.group(1))}
    after = [m for m in ev if m.start() > best.start()]
    if after:
        m = after[0]
        res["decode_tok_s"] = float(m.group(3))
        res["decode_tokens"] = int(m.group(2))
        res["decode_ms"] = float(m.group(1))
    return res


def kill_lm():
    for image in ("LM Studio.exe", "llama-server.exe"):
        r = subprocess.run(["taskkill", "/F", "/T", "/IM",
                            image], capture_output=True,
                           text=True, timeout=30)
        print(f"  taskkill {image}: "
              f"{(r.stdout or r.stderr or '').strip()[:120]}",
              flush=True)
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


def proc_forensics():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-CimInstance Win32_Process | Where-Object { "
         "$_.Name -match 'llama|LM Studio|llmster' } | "
         "ForEach-Object { '{0} pid={1} ppid={2} :: {3}' "
         "-f $_.Name, $_.ProcessId, $_.ParentProcessId, "
         "$_.CommandLine }"],
        capture_output=True, text=True, timeout=60)
    out = (r.stdout or "").strip()
    print("  PROCESSES:", flush=True)
    for ln in out.splitlines():
        print("   P:", ln[:400], flush=True)
    if not out:
        print("   (none matched)", flush=True)


print("=== extra recon (version, prefs, engines) ===",
      flush=True)
r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     f"(Get-Item '{LMS_EXE}').VersionInfo | "
     "ForEach-Object { 'FileVersion=' + $_.FileVersion + "
     "' ProductVersion=' + $_.ProductVersion }"],
    capture_output=True, text=True, timeout=60)
LM_VERSION = (r.stdout or "").strip()
print("LM Studio exe:", LM_VERSION, flush=True)
for name in ("backend-preferences-v2.json",
             "hardware-config.json"):
    p = os.path.join(USER, ".lmstudio", ".internal", name)
    try:
        with open(p, errors="replace") as f:
            print(f"--- {name} ---", flush=True)
            print(f.read()[:2500], flush=True)
    except OSError as e:
        print(f"--- {name} unreadable: {e}", flush=True)
lms = os.path.join(USER, ".lmstudio", "bin", "lms.exe")
if os.path.exists(lms):
    try:
        r = subprocess.run([lms, "runtime", "ls"],
                           capture_output=True, text=True,
                           timeout=120)
        print("$ lms runtime ls ->",
              ((r.stdout or "") + (r.stderr or "")).strip()
              [:2500], flush=True)
    except Exception as e:
        print("$ lms runtime ls failed:", e, flush=True)

hosted = {}
print("\n=== ARM A: HOSTED (LM Studio) ===", flush=True)
if not lm_up():
    print("  LM Studio not running; launching", flush=True)
    launch_lm()
if gate_wait("hosted-pre", need_lm=True):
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
    except Exception as e:
        print("  JIT LOAD FAILED:", e, flush=True)
    print("  loaded now:", lm_loaded(), flush=True)
    proc_forensics()
    g0 = gpu_mem()
    print(f"  GPU loaded-idle: {g0}; RAM free "
          f"{ram_free_gb():.1f} GB", flush=True)
    hosted["loaded_idle_gpu"] = g0
    smp = Sampler()
    smp.start()
    t0 = time.time()
    try:
        resp = http(LM, "/v1/chat/completions",
                    {"model": MID,
                     "messages": [{"role": "user",
                                   "content": LONG_PROMPT}],
                     "max_tokens": 300, "temperature": 0},
                    timeout=1200)
        wall = time.time() - t0
        print(f"  long prompt: wall {wall:.1f}s usage="
              f"{resp.get('usage', {})}", flush=True)
        print(f"  response keys: {sorted(resp.keys())}",
              flush=True)
        if "stats" in resp:
            print(f"  stats: {resp['stats']}", flush=True)
    except Exception as e:
        print("  LONG PROMPT FAILED:", e, flush=True)
    peak = smp.halt()
    print(f"  GPU during run: peak ded {peak[0]:.0f} MB, "
          f"peak shared {peak[1]:.0f} MB ({peak[2]} samples)",
          flush=True)
    hosted["peak_gpu"] = peak
    time.sleep(3)
    delta = log_delta(snap)
    tm = parse_timings(delta)
    print("  parsed timings (hosted):", tm, flush=True)
    hosted["timings"] = tm
    tens = [ln for ln in delta.splitlines()
            if "tensile" in ln.lower()]
    print(f"  tensile lines in delta: {len(tens)}",
          flush=True)
    print_init_lines(delta, "hosted")
else:
    print("  GATE NEVER PASSED -- hosted arm skipped",
          flush=True)

print("\n=== kill LM Studio before standalone ===",
      flush=True)
kill_lm()

stand = {}
print("\n=== ARM B: STANDALONE vendor server ===",
      flush=True)
if gate_wait("stand-pre", need_lm=False):
    logpath = os.path.join(TMP, "lm-anomaly-stand.log")
    env = dict(os.environ)
    env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN
                   + os.pathsep + env.get("PATH", ""))
    args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
            "--port", str(PORT), "-c", "16384", "-t", "12",
            "-np", "1", "-ngl", "99", "-fa", "1",
            "-ctk", "q8_0", "-ctv", "q8_0"]
    print("server cmd:", " ".join(args), flush=True)
    proc = None
    try:
        lf = open(logpath, "w")
        proc = subprocess.Popen(args, stdout=lf,
                                stderr=subprocess.STDOUT,
                                env=env, cwd=BACKEND)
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
        print("  healthy:", healthy, flush=True)
        if healthy:
            g0 = gpu_mem()
            print(f"  GPU loaded-idle: {g0}; RAM free "
                  f"{ram_free_gb():.1f} GB", flush=True)
            stand["loaded_idle_gpu"] = g0
            smp = Sampler()
            smp.start()
            r2 = http(BASE, "/v1/chat/completions",
                      {"messages": [{"role": "user",
                                     "content": LONG_PROMPT}],
                       "max_tokens": 300, "temperature": 0},
                      timeout=1200)
            peak = smp.halt()
            tm2 = r2.get("timings", {}) or {}
            print(f"  timings: prompt_n="
                  f"{tm2.get('prompt_n')} "
                  f"prompt_per_second="
                  f"{tm2.get('prompt_per_second')} "
                  f"predicted_n={tm2.get('predicted_n')} "
                  f"predicted_per_second="
                  f"{tm2.get('predicted_per_second')}",
                  flush=True)
            stand["timings"] = tm2
            print(f"  GPU during run: peak ded "
                  f"{peak[0]:.0f} MB, peak shared "
                  f"{peak[1]:.0f} MB ({peak[2]} samples)",
                  flush=True)
            stand["peak_gpu"] = peak
            if peak[1] > TRIP_SHARED_MB:
                print("  SHARED TRIP -- spill suspected",
                      flush=True)
    finally:
        if proc is not None:
            subprocess.run(["taskkill", "/PID",
                            str(proc.pid), "/T", "/F"],
                           capture_output=True, text=True,
                           timeout=30)
        time.sleep(8)
    try:
        with open(logpath, errors="replace") as f:
            slog = f.read()
        print_init_lines(slog, "standalone")
    except OSError as e:
        print("  (stand log unreadable:", e, ")", flush=True)
else:
    print("  GATE NEVER PASSED -- standalone arm skipped",
          flush=True)

print("\n=== restore: LM Studio normal, empty ===",
      flush=True)
launch_lm()
try:
    print("LM loaded (must be none):",
          lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM loaded check failed:", e, flush=True)
print("GPU final:", gpu_mem(), "RAM free:",
      ram_free_gb(), flush=True)

print("\n=== SUMMARY ===", flush=True)
print("LM Studio exe:", LM_VERSION, flush=True)
print("HOSTED:", hosted, flush=True)
print("STANDALONE:", stand, flush=True)
print("LM-ANOMALY-PAIR DONE", flush=True)
