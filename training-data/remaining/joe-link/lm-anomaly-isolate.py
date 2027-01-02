# lm-anomaly-isolate.py -- LM anomaly hunt, Task 2:
# isolation arms, one variable at a time.
# Step 0: capture the ORIGINAL Q3 concrete config
#   bytes (restored verbatim at the end) and the
#   standalone server's startup log slice (from the
#   pair job's %TEMP% log) for init comparison.
# Step 1: FORENSICS -- launch LM Studio, JIT load,
#   dump the FULL llama-server.exe command line (no
#   truncation) + the engine startup slice of the
#   server-log delta (kv/cache/offload/flash/batch/
#   alloc/buffer/device lines).
# Arms (each: edit config -> kill+relaunch LM -> gate
# -> JIT load -> same 3,652-token prompt, 300 max ->
# log timings + GPU loaded-idle + during-run peaks):
#   A1 offloadKVCacheToGpu=true (only if forensics
#      suggests KV is not GPU-resident; else run it
#      anyway as the prime suspect unless the cmdline
#      proves KV offload already on)
#   A2 flashAttention -- set to the opposite of the
#      state the cmdline shows; verify via the new
#      cmdline whether the field was honored
#   A3 contextLength 8192
#   A4 threads auto (cpuThreadPoolSize field removed)
# Restore: original config bytes rewritten, LM
# relaunched normally, verified empty. ASCII only.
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
LM = "http://127.0.0.1:1298"
LOGDIR = os.path.join(USER, ".lmstudio", "server-logs",
                      "2026-11")
DETACHED = 0x00000008 | 0x00000200
MID = "unsloth/qwen3-coder-30b-a3b-instruct"
CFG = os.path.join(
    USER, ".lmstudio", ".internal",
    "user-concrete-model-default-config", "unsloth",
    "Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf.json")
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")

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


def parse_timings(text):
    pe = list(re.finditer(
        r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) "
        r"tokens \(.*?([\d.]+) tokens per second\)", text))
    ev = list(re.finditer(
        r"(?<!prompt )eval time\s*=\s*([\d.]+) ms /\s*(\d+) "
        r"tokens \(.*?([\d.]+) tokens per second\)", text))
    best = None
    for m in pe:
        if 3500 <= int(m.group(2)) <= 3800:
            best = m
    if best is None and pe:
        best = pe[-1]
    if best is None:
        return None
    res = {"prefill_tok_s": float(best.group(3)),
           "prefill_tokens": int(best.group(2))}
    after = [m for m in ev if m.start() > best.start()]
    if after:
        res["decode_tok_s"] = float(after[0].group(3))
        res["decode_tokens"] = int(after[0].group(2))
    return res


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


def read_cfg():
    with open(CFG, errors="replace") as f:
        return f.read()


def write_cfg_fields(fields):
    cfg = {"preset": "", "operation": {"fields": []},
           "load": {"fields": fields}}
    with open(CFG, "w") as f:
        json.dump(cfg, f, indent=2)


def set_field(fields, key, value):
    out = [f for f in fields if f.get("key") != key]
    if value is not None:
        out.append({"key": key, "value": value})
    return out


BASE_FIELDS = [
    {"key": "llm.load.contextLength", "value": 16384},
    {"key": "llm.load.llama.cpuThreadPoolSize", "value": 12},
    {"key": "llm.load.llama.acceleration.offloadRatio",
     "value": 1.0},
    {"key": "llm.load.numParallelSessions", "value": 1},
    {"key": "llm.load.llama.keepModelInMemory",
     "value": False},
]

SLICE_KEYS = ("kv", "cache", "offload", "flash", "batch",
              "mmap", "alloc", "buffer", "device", "hip",
              "rocm", "sched", "graph", "n_ctx", "threads",
              "cpu", "gpu")


def print_slice(text, tag, cap=120):
    lines = [ln for ln in text.splitlines()
             if any(k in ln.lower() for k in SLICE_KEYS)
             and "max_context_length" not in ln
             and "print_timing" not in ln]
    print(f"  [{tag}] startup-slice lines: {len(lines)}",
          flush=True)
    for ln in lines[:cap]:
        print("   S:", ln.strip()[:250], flush=True)


def run_arm(tag, fields):
    """Edit config -> relaunch -> gate -> load -> run ->
    timings. Returns result dict."""
    print(f"\n=== ARM {tag} ===", flush=True)
    print("  fields:", json.dumps(fields), flush=True)
    write_cfg_fields(fields)
    kill_lm()
    if not launch_lm():
        return {"tag": tag, "error": "LM launch failed"}
    if not gate_wait(f"{tag}-pre"):
        return {"tag": tag, "error": "gate failed"}
    snap = log_snapshot()
    res = {"tag": tag}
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
        res["error"] = str(e)
        return res
    res["cmdline"] = server_cmdline()
    print("  CMDLINE:", res["cmdline"][:1500], flush=True)
    g0 = gpu_mem()
    res["loaded_idle_gpu"] = g0
    print(f"  GPU loaded-idle: {g0}; RAM free "
          f"{ram_free_gb():.1f} GB", flush=True)
    smp = Sampler()
    smp.start()
    try:
        resp = http(LM, "/v1/chat/completions",
                    {"model": MID,
                     "messages": [{"role": "user",
                                   "content": LONG_PROMPT}],
                     "max_tokens": 300, "temperature": 0},
                    timeout=1200)
        print(f"  long prompt usage={resp.get('usage', {})}",
              flush=True)
    except Exception as e:
        print("  LONG PROMPT FAILED:", e, flush=True)
        res["error"] = str(e)
    res["peak_gpu"] = smp.halt()
    print(f"  GPU during run: peak {res['peak_gpu']}",
          flush=True)
    time.sleep(3)
    delta = log_delta(snap)
    res["timings"] = parse_timings(delta)
    print("  timings:", res["timings"], flush=True)
    res["delta"] = delta
    return res


print("=== STEP 0: originals ===", flush=True)
ORIG_CFG = read_cfg()
print("original Q3 config bytes:", len(ORIG_CFG), flush=True)
print(ORIG_CFG[:1200], flush=True)
stand_log = os.path.join(TMP, "lm-anomaly-stand.log")
try:
    with open(stand_log, errors="replace") as f:
        slog = f.read()
    print(f"standalone log: {len(slog)} chars; startup "
          "slice:", flush=True)
    print_slice(slog, "standalone-prev", cap=40)
except OSError as e:
    print("standalone log unreadable:", e, flush=True)

print("\n=== STEP 1: FORENSICS (config as found) ===",
      flush=True)
fore = run_arm("FORENSICS-baseline", list(BASE_FIELDS))
if fore.get("delta"):
    print_slice(fore["delta"], "hosted-baseline", cap=60)
cmd = fore.get("cmdline", "") or ""
print("cmdline flags of interest:", flush=True)
for pat in (r"--flash-attn[= ](\S+)", r"--cache-type-k[= ](\S+)",
            r"--cache-type-v[= ](\S+)", r"--batch-size[= ](\S+)",
            r"--ubatch-size[= ](\S+)", r"--no-kv-offload",
            r"--kv-offload", r"--no-mmap", r"--mmap",
            r"--threads[= ](\S+)", r"-t (\d+)", r"-c (\d+)",
            r"--ctx-size[= ](\S+)", r"-ngl (\d+)",
            r"--n-gpu-layers[= ](\S+)", r"--parallel[= ](\S+)",
            r"-np (\d+)"):
    m = re.search(pat, cmd)
    print(f"   {pat}: {m.group(0) if m else '(absent)'}",
          flush=True)

results = [fore]

# A1: KV offload to GPU
a1 = run_arm("A1-kvoffload-true",
             set_field(list(BASE_FIELDS),
                       "llm.load.offloadKVCacheToGpu", True))
results.append(a1)

# A2: flash attention -- opposite of forensics state
fa_on = "--flash-attn on" in cmd or "--flash-attn=on" in cmd \
    or "--flash-attn true" in cmd
fa_target = not fa_on
print(f"\n(forensics FA appears {'ON' if fa_on else 'OFF/absent'}"
      f"; A2 will set flashAttention={fa_target})", flush=True)
a2 = run_arm("A2-flashAttention-" + str(fa_target),
             set_field(list(BASE_FIELDS),
                       "llm.load.llama.flashAttention",
                       fa_target))
results.append(a2)
if a2.get("cmdline"):
    print("  A2 cmdline honored check: flash-attn in new "
          "cmdline:",
          ("--flash-attn" in a2["cmdline"]), flush=True)

# A3: context 8192
a3 = run_arm("A3-ctx8192",
             set_field(list(BASE_FIELDS),
                       "llm.load.contextLength", 8192))
results.append(a3)

# A4: threads auto (field removed)
a4 = run_arm("A4-threads-auto",
             set_field(list(BASE_FIELDS),
                       "llm.load.llama.cpuThreadPoolSize", None))
results.append(a4)
if a4.get("delta"):
    th = [ln for ln in a4["delta"].splitlines()
          if "threadpool" in ln.lower()]
    for ln in th[:3]:
        print("   TH:", ln.strip()[:200], flush=True)

print("\n=== RESTORE original config ===", flush=True)
with open(CFG, "w") as f:
    f.write(ORIG_CFG)
back = read_cfg()
print("config restored byte-identical:", back == ORIG_CFG,
      flush=True)
kill_lm()
launch_lm()
try:
    print("LM loaded (must be none):",
          lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", e, flush=True)
print("GPU final:", gpu_mem(), "RAM free:",
      ram_free_gb(), flush=True)

print("\n=== SUMMARY ===", flush=True)
for r in results:
    print(f"  {r.get('tag')}: timings={r.get('timings')} "
          f"loaded_idle={r.get('loaded_idle_gpu')} "
          f"peak={r.get('peak_gpu')} "
          f"error={r.get('error')}", flush=True)
print("LM-ANOMALY-ISOLATE DONE", flush=True)
