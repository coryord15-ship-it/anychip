# ext-e5-stacked.py -- Overnight chain extension E5:
# do the night's wins COMPOSE? One stacked serving
# recipe on the official Vulkan b12843 server:
#   -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -c 16384
#   --ubatch-size 2048      (knob sweep: +22.3% pp4096)
#   --spec-type ngram-mod   (Batch 2: 2.15-2.17x rewrites)
#   prompt cache at defaults (cache link: 95.8% saving)
# Three measurements, server-reported timings only,
# clean-machine gate before each fresh server:
#   A1 matched battery (exact 4 prompts / method of
#      VULKAN-VS-ROCM-MATCHED-RESULTS.md; ref 194.44)
#   A2 long-prompt pair (exact steam passage of the
#      cache link; ref req1 3665 tok / 1077.8 ms,
#      req2 17 tok processed / 45.69 ms)
#   B  rewrite test (exact files/prompts of Batch 2
#      arm 2 run 2, + --jinja as there; ref ~389.6
#      tok/s for b12843+ngram at ub defaults)
# ASCII only.
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK = r"D:\YourProject\moe-arm2\vulkan-official\b12843"
SERVER = os.path.join(VK, "llama-server.exe")
Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LM = "http://127.0.0.1:1298"
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")
TRIP_SHARED_MB = 1500.0

# ---------- matched battery prompts (exact) ----------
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

# ---------- rewrite files (exact Batch 2 builder) ----------
BLOCK = '''
def {fn}(records, config):
    """Apply the {fn} step to a list of records."""
    results = []
    threshold = config.get("threshold", 0.75)
    window = config.get("window", 16)
    for index, record in enumerate(records):
        score = 0.0
        for key, weight in config["weights"].items():
            value = record.get(key, 0.0)
            score += value * weight
        if score >= threshold:
            record = dict(record)
            record["score"] = round(score, 4)
            record["rank"] = index
            results.append(record)
    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:window]


def summarize_{fn}(records):
    total = sum(r.get("score", 0.0) for r in records)
    count = len(records)
    return {{"count": count, "mean": total / max(count, 1)}}

'''

TAIL = '''

def main():
    config = {"threshold": 0.5, "window": 8,
              "weights": {"alpha": 0.6, "beta": 0.4}}
    data = [{"alpha": 0.9, "beta": 0.1},
            {"alpha": 0.2, "beta": 0.8}]
    out = {fn}(data, config)
    print(summarize_{fn}(out))


if __name__ == "__main__":
    main()
'''

TASKS = [
    ("process_batch", "run_batch"),
    ("compute_totals", "aggregate_totals"),
    ("render_report", "build_report"),
]


def build_file(fn):
    parts = [f"# module for the {fn} pipeline\n"
             f"import math\n"]
    total = len(parts[0])
    i = 0
    while total < 5600:
        blk = BLOCK.format(fn=f"{fn}_{i}")
        parts.append(blk)
        total += len(blk)
        i += 1
    parts.append(TAIL.replace("{fn}", f"{fn}_0"))
    return "".join(parts)


FILES = {fn: build_file(fn) for fn, _ in TASKS}
for fn, txt in FILES.items():
    print(f"file {fn}: {len(txt)} chars", flush=True)

# ---------- long prompts (exact cache-link text) ----------
PARA = ("The history of the steam engine stretches from "
        "the aeolipile of Hero of Alexandria through the "
        "atmospheric engines of Newcomen and the separate "
        "condenser of James Watt, whose improvements in "
        "efficiency turned a mine pump into the prime mover "
        "of the industrial revolution, driving factories, "
        "locomotives and steamships across the nineteenth "
        "century world. ")
BODY = PARA * 55
HEAD = ("Read the following passage carefully and answer the "
        "question at the end.\n\n")
PROMPT_A = (HEAD + BODY +
            "\nQuestion: Summarise the passage in one sentence.\nAnswer:")
PROMPT_B = (HEAD + BODY +
            "\nQuestion: Name three inventions or machines mentioned "
            "in the passage.\nAnswer:")

# ---------------- helpers ---------------------------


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


def chat_full(messages, max_tokens, timeout=1200, model=None):
    payload = {"messages": messages,
               "max_tokens": max_tokens, "temperature": 0}
    if model:
        payload["model"] = model
    r = http(BASE, "/v1/chat/completions", payload,
             timeout=timeout)
    content = ""
    try:
        content = r["choices"][0]["message"]["content"]
    except Exception:
        pass
    return r.get("timings") or {}, content


def launch(tag, extra_args):
    logpath = os.path.join(TMP, f"ext-e5-{tag}.log")
    args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
            "--port", str(PORT), "-c", "16384",
            "-ctk", "q8_0", "-ctv", "q8_0",
            "-t", "12", "-np", "1", "-ngl", "99",
            "-fa", "1",
            "--ubatch-size", "2048",
            "--spec-type", "ngram-mod"] + extra_args
    print(f"PHASE {tag} launch:", " ".join(args), flush=True)
    lf = open(logpath, "w")
    proc = subprocess.Popen(args, stdout=lf,
                            stderr=subprocess.STDOUT, cwd=VK)
    print(f"PHASE {tag} server pid:", proc.pid, flush=True)
    deadline = time.time() + 420
    healthy = False
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"PHASE {tag}: SERVER EXITED EARLY "
                  f"rc={proc.returncode}", flush=True)
            break
        try:
            http(BASE, "/health", timeout=5)
            healthy = True
            break
        except Exception:
            time.sleep(4)
    print(f"PHASE {tag} healthy: {healthy}", flush=True)
    return proc, logpath, healthy


def kill_tree(proc, tag):
    if proc is not None:
        subprocess.run(["taskkill", "/PID", str(proc.pid),
                        "/T", "/F"], capture_output=True,
                       text=True, timeout=30)
        print(f"PHASE {tag}: server tree killed", flush=True)
    time.sleep(8)


PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens")
EVAL_RE = re.compile(
    r"(?<!prompt )eval time\s*=\s*([\d.]+) ms /\s*(\d+) tokens")


def log_since(logpath, pos):
    try:
        with open(logpath, encoding="utf-8",
                  errors="replace") as f:
            f.seek(pos)
            return f.read(), f.tell()
    except OSError:
        return "", pos


def log_size(logpath):
    try:
        return os.path.getsize(logpath)
    except OSError:
        return 0


SUMMARY = {}

# ================= PHASE A =================
print("=== PHASE A: stacked server (battery + long) ===",
      flush=True)
proc = None
logpath = None
try:
    if not gate_wait("A-pre"):
        print("PHASE A: GATE NEVER PASSED", flush=True)
    else:
        proc, logpath, healthy = launch("A", [])
        if healthy:
            print(f"  GPU loaded: {gpu_mem()}; RAM free "
                  f"{ram_free_gb():.1f} GB", flush=True)
            # A1: matched battery
            tm, _c = chat_full(
                [{"role": "user", "content": PROMPTS[0][1]}],
                300)
            print(f"  warmup (code, not scored): decode "
                  f"{tm.get('predicted_per_second', 0):.2f} "
                  "tok/s", flush=True)
            pass_means = []
            degraded = False
            for p in (1, 2):
                rows = []
                prow = []
                for name, prompt in PROMPTS:
                    tm, _c = chat_full(
                        [{"role": "user", "content": prompt}],
                        300)
                    pps = tm.get("predicted_per_second", 0.0)
                    pn = tm.get("predicted_n", 0)
                    pp = tm.get("prompt_per_second", 0.0)
                    dn = tm.get("draft_n", None)
                    da = tm.get("draft_n_accepted", None)
                    rows.append(pps)
                    prow.append(pp)
                    print(f"  A p{p} {name}: decode "
                          f"{pps:.2f} tok/s ({pn} tok), "
                          f"prompt {pp:.1f} tok/s, "
                          f"draft_n={dn} accepted={da}",
                          flush=True)
                mean = sum(rows) / len(rows)
                pmean = sum(prow) / len(prow)
                pass_means.append(mean)
                print(f"  A p{p} BATTERY MEAN: decode "
                      f"{mean:.2f} tok/s, prompt "
                      f"{pmean:.1f} tok/s", flush=True)
                g = gpu_mem()
                ram_now = ram_free_gb()
                print(f"  after p{p}: GPU {g}; RAM free "
                      f"{ram_now:.1f} GB", flush=True)
                if (g is not None and g[1] > TRIP_SHARED_MB) \
                        or ram_now < 8.0:
                    degraded = True
                    print("  !! DEGRADED mid-battery "
                          "(shared/RAM trip)", flush=True)
            if pass_means:
                grand = sum(pass_means) / len(pass_means)
                SUMMARY["battery_grand"] = grand
                SUMMARY["battery_passes"] = pass_means
                print(f"  A BATTERY GRAND MEAN: {grand:.2f} "
                      "tok/s (ref plain Vulkan 194.44; "
                      f"degraded={degraded})", flush=True)
            # A2: long-prompt pair (cache at defaults)
            for label, pr in (("reqA-full", PROMPT_A),
                              ("reqB-sameprefix", PROMPT_B)):
                pos = log_size(logpath)
                tm, content = chat_full(
                    [{"role": "user", "content": pr}], 48,
                    model="local")
                time.sleep(1.0)
                seg, _ = log_since(logpath, pos)
                pe = PROMPT_EVAL_RE.findall(seg)
                ev = EVAL_RE.findall(seg)
                cache_hits = [ln.strip()[:200]
                              for ln in seg.splitlines()
                              if "cache" in ln.lower()
                              or "n_past" in ln.lower()]
                print(f"  A2 {label}: timings={tm}",
                      flush=True)
                print(f"  A2 {label}: log prompt-eval={pe} "
                      f"eval={ev} out_chars={len(content)}",
                      flush=True)
                for ln in cache_hits[:6]:
                    print("   log|", ln, flush=True)
                SUMMARY[label] = tm
            print(f"  GPU after A2: {gpu_mem()}; RAM free "
                  f"{ram_free_gb():.1f} GB", flush=True)
finally:
    kill_tree(proc, "A")

time.sleep(10)

# ================= PHASE B =================
print("=== PHASE B: stacked server + jinja (rewrites) ===",
      flush=True)
proc = None
logpath = None
try:
    if not gate_wait("B-pre"):
        print("PHASE B: GATE NEVER PASSED", flush=True)
    else:
        proc, logpath, healthy = launch("B", ["--jinja"])
        if healthy:
            print(f"  GPU loaded: {gpu_mem()}; RAM free "
                  f"{ram_free_gb():.1f} GB", flush=True)
            for fn, _new in TASKS:
                try:
                    tk = http(BASE, "/tokenize",
                              {"content": FILES[fn]},
                              timeout=60)
                    print(f"  B file {fn}: "
                          f"{len(tk.get('tokens', []))} tokens",
                          flush=True)
                except Exception as e:
                    print("  tokenize failed:", repr(e),
                          flush=True)
            rates = []
            for fn, new in TASKS:
                prompt = (
                    "Here is a Python file:\n\n```python\n"
                    + FILES[fn]
                    + "\n```\n\nRename the function family "
                    + f"`{fn}` to `{new}` everywhere it "
                    "appears (every definition and call) and "
                    "return the whole file, exactly as given "
                    "apart from the rename. Output only the "
                    "file contents, no commentary, no code "
                    "fences.")
                tm, content = chat_full(
                    [{"role": "user", "content": prompt}],
                    2600)
                h = hashlib.sha256(
                    content.encode()).hexdigest()[:12]
                pps = tm.get("predicted_per_second", 0.0)
                rates.append(pps)
                print(f"  B task {fn}->{new}: decode "
                      f"{pps:.2f} tok/s; timings={tm}; "
                      f"out_chars={len(content)} out_sha={h}",
                      flush=True)
                g = gpu_mem()
                print(f"  B GPU after task: {g}", flush=True)
                if g is not None and g[1] > TRIP_SHARED_MB:
                    print("  !! SHARED TRIP in phase B",
                          flush=True)
            if rates:
                mean = sum(rates) / len(rates)
                SUMMARY["rewrite_mean"] = mean
                SUMMARY["rewrite_rates"] = rates
                print(f"  B REWRITE MEAN: {mean:.2f} tok/s "
                      "(ref b12843+ngram ub-default "
                      "389.57)", flush=True)
            # draft-acceptance lines from the server log
            try:
                with open(logpath, encoding="utf-8",
                          errors="replace") as f:
                    lines = f.read().splitlines()
                hits = [ln for ln in lines
                        if any(k in ln.lower() for k in
                               ("accept", "draft",
                                "speculative", "ngram"))]
                print(f"  B log draft/spec lines: {len(hits)}",
                      flush=True)
                for ln in hits[-15:]:
                    print("   log|", ln.rstrip()[:220],
                          flush=True)
            except Exception as e:
                print("  log read failed:", repr(e),
                      flush=True)
finally:
    kill_tree(proc, "B")

# ================= final state =================
print("=== final state ===", flush=True)
r = subprocess.run(
    ["powershell", "-NoProfile", "-Command",
     "Get-Process llama-server -ErrorAction "
     "SilentlyContinue | ForEach-Object { $_.Id }"],
    capture_output=True, text=True, timeout=60)
print("llama-server processes left:",
      (r.stdout or "").strip() or "(none)", flush=True)
try:
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)

print("=== SUMMARY ===", flush=True)
print("SUMMARY_JSON:", json.dumps(SUMMARY), flush=True)
print("E5 STACKED DONE", flush=True)
