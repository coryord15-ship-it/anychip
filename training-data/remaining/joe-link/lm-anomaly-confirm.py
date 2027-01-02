# lm-anomaly-confirm.py -- LM anomaly hunt, confirm
# round after the isolate job found --flash-attn off
# in LM Studio's spawn flags.
# Step 0 (harvest): grep the isolate job's stored
#   output for its flag table + A2 cmdline lines
#   (they scrolled past the client's output tail).
# C1: config = baseline + flashAttention=true.
#   Relaunch, gate, JIT load, print cmdline, run the
#   3,652-token prompt (prefill repeat) AND the
#   standard battery code prompt (300 tok, shallow)
#   for a hosted decode number comparable to the
#   standalone battery's ~142-143. GPU sampled.
# C2: C1 + kCacheQuantization/vCacheQuantization
#   q8_0. If the spawn cmdline switches to
#   --cache-type-k q8_0, the fields are honored: run
#   both prompts + GPU. If not, record not-honored
#   and skip the runs.
# Restore original config bytes; LM normal + empty.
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
ISO_JOB = (r"D:\Dropbox\Dropbox\joe-link\jobs"
           r"\20261129-020948-lm-anomaly-isolate")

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
    """Every (prompt eval, following eval) pair with
    token counts, in order."""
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


def run_prompts(tag):
    """Assumes model loaded. Runs LONG (scored) then
    BATTERY; returns pairs + peaks."""
    snap = log_snapshot()
    smp = Sampler()
    smp.start()
    for label, prompt in (("LONG", LONG_PROMPT),
                          ("BATTERY", BATTERY)):
        try:
            r = http(LM, "/v1/chat/completions",
                     {"model": MID,
                      "messages": [{"role": "user",
                                    "content": prompt}],
                      "max_tokens": 300, "temperature": 0},
                     timeout=1200)
            print(f"  {label}: usage={r.get('usage', {})}",
                  flush=True)
        except Exception as e:
            print(f"  {label} FAILED: {e}", flush=True)
        time.sleep(2)
    peak = smp.halt()
    time.sleep(3)
    pairs = all_timing_pairs(log_delta(snap))
    print(f"  [{tag}] pairs: {pairs}", flush=True)
    print(f"  [{tag}] GPU peak during runs: {peak}",
          flush=True)
    return {"pairs": pairs, "peak_gpu": peak}


def arm(tag, fields, run=True):
    print(f"\n=== ARM {tag} ===", flush=True)
    write_cfg_fields(fields)
    kill_lm()
    if not launch_lm():
        return {"tag": tag, "error": "launch failed"}
    if not gate_wait(f"{tag}-pre"):
        return {"tag": tag, "error": "gate failed"}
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
    res["loaded_idle_gpu"] = gpu_mem()
    print(f"  GPU loaded-idle: {res['loaded_idle_gpu']}; "
          f"RAM free {ram_free_gb():.1f} GB", flush=True)
    if run:
        res.update(run_prompts(tag))
    return res


print("=== STEP 0: harvest isolate job output ===",
      flush=True)
try:
    files = sorted(glob.glob(os.path.join(ISO_JOB, "*")))
    print("  job dir files:", [os.path.basename(f)
                               for f in files], flush=True)
    blob = ""
    for f in files:
        if os.path.isfile(f) and os.path.getsize(f) < 300000:
            try:
                with open(f, errors="replace") as fh:
                    blob += fh.read() + "\n"
            except OSError:
                pass
    hits = [ln for ln in blob.splitlines()
            if "CMDLINE:" in ln or "honored" in ln
            or "flags of interest" in ln
            or ln.strip().startswith("--")
            or "(absent)" in ln or "--flash" in ln
            or "--cache-type" in ln or "--ubatch" in ln
            or "--batch" in ln or "kv-offload" in ln
            or "--threads" in ln or "--load-mode" in ln]
    print(f"  harvest hits: {len(hits)}", flush=True)
    for ln in hits[:40]:
        print("   H:", ln.strip()[:300], flush=True)
except Exception as e:
    print("  harvest failed:", e, flush=True)

with open(CFG, errors="replace") as f:
    ORIG_CFG = f.read()
print("config captured:", len(ORIG_CFG), "bytes",
      flush=True)

c1f = set_field(list(BASE_FIELDS),
                "llm.load.llama.flashAttention", True)
c1 = arm("C1-flashAttention-true", c1f, run=True)

c2f = set_field(list(c1f),
                "llm.load.llama.kCacheQuantization", "q8_0")
c2f = set_field(c2f, "llm.load.llama.vCacheQuantization",
                "q8_0")
c2cmd = arm("C2-plus-KV-q8_0", c2f, run=False)
honored = ("--cache-type-k q8_0" in (c2cmd.get("cmdline")
                                     or "")
           or "--cache-type-k=q8_0" in (c2cmd.get("cmdline")
                                        or ""))
print("  C2 KV fields honored (cmdline q8_0):", honored,
      flush=True)
c2 = c2cmd
if honored and not c2cmd.get("error"):
    c2.update(run_prompts("C2-plus-KV-q8_0"))

print("\n=== RESTORE ===", flush=True)
with open(CFG, "w") as f:
    f.write(ORIG_CFG)
with open(CFG, errors="replace") as f:
    print("config restored byte-identical:",
          f.read() == ORIG_CFG, flush=True)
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
for r in (c1, c2):
    print(f"  {r.get('tag')}: pairs={r.get('pairs')} "
          f"loaded_idle={r.get('loaded_idle_gpu')} "
          f"peak={r.get('peak_gpu')} "
          f"error={r.get('error')}", flush=True)
print("LM-ANOMALY-CONFIRM DONE", flush=True)
