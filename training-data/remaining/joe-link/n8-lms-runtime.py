# n8-lms-runtime.py -- Bob N8: LM Studio runtime
# fair fight on 0.4.28. Same Q3, same concrete
# config (flashAttention now true in it), hosted on
# LM Studio's VULKAN runtime vs its ROCM runtime,
# FA on both. Runtime switch mirrors
# lm-anomaly-vulkan.py exactly: lms runtime select,
# kill LM Studio, relaunch --run-as-service, JIT
# chat load via port 1298. Battery mirrors
# VULKAN-VS-ROCM-MATCHED-RESULTS.md / ext-e5
# phase A1: warmup (code, unscored) + 2 passes of
# code/math/story/chat, temp 0, 300 max tokens.
# Plus the 3,652-token steam long prompt per arm
# for prefill. Timings: response timings block if
# present, cross-checked against LM Studio server
# log prompt-eval/eval pairs (per-request deltas).
# ROCm selection restored + verified no matter
# what (try/finally); LM Studio left running EMPTY
# on the ROCm runtime. ASCII only.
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
LMS = os.path.join(USER, ".lmstudio")
LMS_EXE = r"C:\Program Files\LM Studio\LM Studio.exe"
LMS_CLI = os.path.join(LMS, "bin", "lms.exe")
LM = "http://127.0.0.1:1298"
LOGROOT = os.path.join(LMS, "server-logs")
DETACHED = 0x00000008 | 0x00000200
MID = "unsloth/qwen3-coder-30b-a3b-instruct"
VK_ENGINE = "llama.cpp-win-x86_64-vulkan-avx2@2.73.0"
ROCM_ENGINE = "llama.cpp-win-x86_64-amd-rocm-avx2@2.83.0"
CFG = os.path.join(
    LMS, ".internal", "user-concrete-model-default-config",
    "unsloth", "Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf.json")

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

PROMPTS = [
    ("code",
     "Write a Python function that implements a binary "
     "search tree with insert, delete, and in-order "
     "traversal. Include docstrings and example usage."),
    ("math",
     "Prove that the sum of the first n odd numbers equals "
     "n squared, then compute the sum of the first 500 odd "
     "numbers step by step."),
    ("story",
     "Write the opening of a fantasy story about a "
     "lighthouse keeper who finds a door in the sea caves "
     "below the lighthouse."),
    ("chat",
     "Explain how to change a bicycle tire, then give tips "
     "for avoiding flat tires in the future."),
]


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


class Sampler:
    def __init__(self):
        self.peak_ded = 0.0
        self.peak_shr = 0.0
        self.min_ram = 999.0
        self.stop = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.is_set():
            m = gpu_mem()
            if m:
                self.peak_ded = max(self.peak_ded, m[0])
                self.peak_shr = max(self.peak_shr, m[1])
            self.min_ram = min(self.min_ram, ram_free_gb())
            self.stop.wait(1.0)

    def start(self):
        self.th.start()

    def halt(self):
        self.stop.set()
        self.th.join(timeout=15)
        return (self.peak_ded, self.peak_shr, self.min_ram)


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


def kill_lm():
    for image in ("LM Studio.exe", "llama-server.exe"):
        subprocess.run(["taskkill", "/F", "/T", "/IM", image],
                       capture_output=True, text=True, timeout=30)
    for i in range(12):
        if not lm_up():
            break
        time.sleep(5)
    time.sleep(4)
    print("  API up after kill:", lm_up(), flush=True)


def launch_lm():
    p = subprocess.Popen([LMS_EXE, "--run-as-service"],
                         creationflags=DETACHED, close_fds=True)
    print(f"  launched LM Studio pid {p.pid}", flush=True)
    for i in range(36):
        if lm_up():
            print(f"  API up after ~{(i + 1) * 5}s", flush=True)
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
    r = subprocess.run([LMS_CLI] + args, capture_output=True,
                       text=True, timeout=timeout)
    out = ((r.stdout or "") + (r.stderr or "")).strip()
    print(f"$ lms {' '.join(args)} -> rc={r.returncode}",
          flush=True)
    print("  ", out[:2000], flush=True)
    return out


def chat(prompt, max_tokens=300):
    r = http("/v1/chat/completions",
             {"model": MID,
              "messages": [{"role": "user", "content": prompt}],
              "max_tokens": max_tokens, "temperature": 0},
             timeout=1200)
    return r


def run_arm(tag):
    """Gate, JIT load, long prompt + battery. Returns dict."""
    res = {"tag": tag}
    if not gate_wait(tag + "-pre"):
        res["error"] = "gate failed"
        return res
    snap = log_snapshot()
    try:
        t0 = time.time()
        chat("Say OK.", max_tokens=4)
        print(f"  [{tag}] JIT load OK: {time.time() - t0:.1f}s",
              flush=True)
        res["load_ok"] = True
    except Exception as e:
        print(f"  [{tag}] JIT LOAD FAILED: {e}", flush=True)
        res["error"] = str(e)
        return res
    time.sleep(2)
    res["load_pairs"] = timing_pairs(log_delta(snap))
    res["cmdline"] = server_cmdline()
    print(f"  [{tag}] CMDLINE:", res["cmdline"][:1600], flush=True)
    cmdl = res["cmdline"]
    res["fa_on"] = ("--flash-attn on" in cmdl)
    res["backend_folder"] = (
        "amd-rocm" if "amd-rocm" in cmdl else
        "vulkan" if "vulkan" in cmdl else "UNKNOWN")
    print(f"  [{tag}] FA on: {res['fa_on']}; backend folder: "
          f"{res['backend_folder']}", flush=True)
    res["loaded_idle_gpu"] = gpu_mem()
    print(f"  [{tag}] GPU loaded-idle: {res['loaded_idle_gpu']}; "
          f"RAM free {ram_free_gb():.1f} GB", flush=True)

    smp = Sampler()
    smp.start()
    rows = []

    def one(label, prompt):
        s = log_snapshot()
        r = chat(prompt)
        time.sleep(2)
        pairs = timing_pairs(log_delta(s))
        tm = r.get("timings") or {}
        row = {"label": label,
               "resp_predicted_per_second":
                   tm.get("predicted_per_second"),
               "resp_prompt_per_second":
                   tm.get("prompt_per_second"),
               "resp_predicted_n": tm.get("predicted_n"),
               "log_pairs": pairs}
        rows.append(row)
        print(f"  [{tag}] {label}: resp_timings={tm}; "
              f"log_pairs={pairs}", flush=True)

    one("LONG", LONG_PROMPT)
    one("warmup-code", PROMPTS[0][1])
    passes = []
    for p in (1, 2):
        prow = []
        for name, prompt in PROMPTS:
            one(f"p{p}-{name}", prompt)
            prow.append(rows[-1])
        passes.append(prow)
        g = gpu_mem()
        print(f"  [{tag}] after pass {p}: GPU {g}; RAM free "
              f"{ram_free_gb():.1f} GB", flush=True)
    res["rows"] = rows
    res["peak_gpu_min_ram"] = smp.halt()

    # decode per prompt: prefer response timings, fall back
    # to the log pair for that request.
    def dec(row):
        if row["resp_predicted_per_second"]:
            return row["resp_predicted_per_second"]
        if row["log_pairs"]:
            return row["log_pairs"][-1].get("decode_tok_s")
        return None

    res["long_pair"] = rows[0]["log_pairs"][-1] if \
        rows[0]["log_pairs"] else None
    res["long_resp_prompt_per_second"] = \
        rows[0]["resp_prompt_per_second"]
    means = []
    table = []
    for prow in passes:
        vals = [dec(r) for r in prow]
        table.append(vals)
        if all(v is not None for v in vals):
            means.append(sum(vals) / len(vals))
    res["pass_table"] = table
    res["pass_means"] = means
    if means:
        res["grand_mean"] = sum(means) / len(means)
    print(f"  [{tag}] pass means: {means}; GRAND MEAN: "
          f"{res.get('grand_mean')}", flush=True)
    print(f"  [{tag}] LONG pair: {res['long_pair']}", flush=True)
    print(f"  [{tag}] peak GPU / min RAM during arm: "
          f"{res['peak_gpu_min_ram']}", flush=True)

    print(f"  [{tag}] unloading...", flush=True)
    lms(["unload", "--all"])
    time.sleep(3)
    try:
        left = lm_loaded()
    except Exception as e:
        left = f"ERR {e}"
    print(f"  [{tag}] loaded after unload: {left or '(none)'}",
          flush=True)
    res["empty_after_unload"] = (left == [])
    return res


RESULTS = {}
restored = {"done": False}

print("=== as-found state ===", flush=True)
try:
    with open(CFG, encoding="utf-8") as f:
        cfg = json.load(f)
    fa_field = cfg.get("fields", cfg)
    print("Q3 config flashAttention field:",
          json.dumps({k: v for k, v in
                      (fa_field.items() if isinstance(fa_field, dict)
                       else []) if "flash" in k.lower()}),
          flush=True)
    print("Q3 config raw flashAttention mentions:",
          [ln.strip()[:160] for ln in
           json.dumps(cfg).split(",") if "flash" in ln.lower()],
          flush=True)
except Exception as e:
    print("config read failed:", e, flush=True)
ls_before = lms(["runtime", "ls"])
RESULTS["runtime_ls_before"] = ls_before

try:
    print("\n=== PHASE V: select Vulkan ===", flush=True)
    lms(["runtime", "select", VK_ENGINE])
    kill_lm()
    launch_lm()
    RESULTS["vulkan"] = run_arm("VK-hosted")

    print("\n=== PHASE R: restore ROCm + rerun ===", flush=True)
    lms(["runtime", "select", ROCM_ENGINE])
    kill_lm()
    launch_lm()
    ls_mid = lms(["runtime", "ls"])
    RESULTS["runtime_ls_after_restore"] = ls_mid
    restored["ls_shows_rocm"] = ("amd-rocm" in ls_mid)
    RESULTS["rocm"] = run_arm("ROCm-hosted")
    if RESULTS["rocm"].get("backend_folder") == "amd-rocm":
        restored["spawn_shows_rocm"] = True
    restored["done"] = True
finally:
    if not restored.get("done"):
        print("\n=== FINALLY: force ROCm restore ===", flush=True)
        try:
            lms(["unload", "--all"])
        except Exception as e:
            print("unload in finally failed:", e, flush=True)
        lms(["runtime", "select", ROCM_ENGINE])
        kill_lm()
        launch_lm()
        RESULTS["runtime_ls_finally"] = lms(["runtime", "ls"])
    print("\n=== final state ===", flush=True)
    ls_end = lms(["runtime", "ls"])
    RESULTS["runtime_ls_end"] = ls_end
    try:
        print("LM loaded (must be none):",
              lm_loaded() or "(none)", flush=True)
        RESULTS["lm_empty_end"] = (lm_loaded() == [])
    except Exception as e:
        print("LM check failed:", e, flush=True)
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-Process llama-server -ErrorAction SilentlyContinue | "
         "ForEach-Object { $_.Id }"],
        capture_output=True, text=True, timeout=60)
    print("llama-server processes left:",
          (r.stdout or "").strip() or "(none)", flush=True)
    print("GPU final:", gpu_mem(), "RAM free:", ram_free_gb(),
          flush=True)

print("\n=== SUMMARY ===", flush=True)
for k in ("vulkan", "rocm"):
    v = RESULTS.get(k, {})
    print(f"{k}: grand_mean={v.get('grand_mean')} "
          f"pass_means={v.get('pass_means')} "
          f"pass_table={v.get('pass_table')} "
          f"long_pair={v.get('long_pair')} "
          f"fa_on={v.get('fa_on')} "
          f"backend={v.get('backend_folder')} "
          f"loaded_idle_gpu={v.get('loaded_idle_gpu')} "
          f"peak={v.get('peak_gpu_min_ram')} "
          f"error={v.get('error')}", flush=True)
print("RESTORED:", restored, flush=True)
print("LM_EMPTY_END:", RESULTS.get("lm_empty_end"), flush=True)
print("N8-LMS-RUNTIME DONE", flush=True)
