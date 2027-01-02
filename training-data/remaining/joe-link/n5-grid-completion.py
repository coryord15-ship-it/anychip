# n5-grid-completion.py -- N5 completion: Bob's EXACT grid
# (review 14, sec. 5, N5). The first pass (n5-ngram-tuning.py)
# ran defaults, draft caps 2/4 and 3/6, and ngram-map-k4v
# alone. Bob's text actually specified, after the defaults:
#   arm 5: ngram-mod --spec-ngram-mod-n-min 16
#                    --spec-ngram-mod-n-max 32
#   arm 6: ngram-mod --spec-ngram-mod-n-min 64
#                    --spec-ngram-mod-n-max 128
#   arm 7: --spec-type ngram-mod,ngram-map-k4v (combo)
# Same protocol as the first pass, byte for byte: exact
# Batch 2 / E5 phase B rewrite files and prompts, temp 0.7 /
# top-p 0.8 / top-k 20, 2600 max tokens, fresh gated server
# per arm. Combo spelling verified by n5-combo-probe job
# before this run.
# Server: b12843 llama-server, stacked recipe base:
# Q3_K_XL, -c 16384, q8_0 KV, -fa 1, --ubatch-size 2048,
# --jinja. Clean-machine gate before each fresh server.
# NO GGML_VK_DISABLE_MMVQ anywhere (N2 stays out).
# Server-reported timings only. ASCII only.
import hashlib
import json
import os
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
TEMP, TOP_P, TOP_K = 0.7, 0.8, 20

# ---------- rewrite files (exact E5 phase B builder) --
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


def chat_sample(messages, max_tokens, timeout=1200):
    payload = {"messages": messages,
               "max_tokens": max_tokens,
               "temperature": TEMP, "top_p": TOP_P,
               "top_k": TOP_K}
    r = http(BASE, "/v1/chat/completions", payload,
             timeout=timeout)
    content = ""
    try:
        content = r["choices"][0]["message"]["content"]
    except Exception:
        pass
    return r.get("timings") or {}, content


def launch(tag, spec_args):
    logpath = os.path.join(TMP, f"n5-{tag}.log")
    args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
            "--port", str(PORT), "-c", "16384",
            "-ctk", "q8_0", "-ctv", "q8_0",
            "-t", "12", "-np", "1", "-ngl", "99",
            "-fa", "1",
            "--ubatch-size", "2048",
            "--jinja"] + spec_args
    print(f"ARM {tag} launch:", " ".join(args), flush=True)
    lf = open(logpath, "w")
    proc = subprocess.Popen(args, stdout=lf,
                            stderr=subprocess.STDOUT, cwd=VK)
    print(f"ARM {tag} server pid:", proc.pid, flush=True)
    deadline = time.time() + 420
    healthy = False
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"ARM {tag}: SERVER EXITED EARLY "
                  f"rc={proc.returncode}", flush=True)
            break
        try:
            http(BASE, "/health", timeout=5)
            healthy = True
            break
        except Exception:
            time.sleep(4)
    print(f"ARM {tag} healthy: {healthy}", flush=True)
    return proc, logpath, healthy


def kill_tree(proc, tag):
    if proc is not None:
        subprocess.run(["taskkill", "/PID", str(proc.pid),
                        "/T", "/F"], capture_output=True,
                       text=True, timeout=30)
        print(f"ARM {tag}: server tree killed", flush=True)
    time.sleep(8)


ARMS = [
    ("mod-16-32", ["--spec-type", "ngram-mod",
                   "--spec-ngram-mod-n-min", "16",
                   "--spec-ngram-mod-n-max", "32"]),
    ("mod-64-128", ["--spec-type", "ngram-mod",
                    "--spec-ngram-mod-n-min", "64",
                    "--spec-ngram-mod-n-max", "128"]),
    ("combo-mod-map", ["--spec-type",
                       "ngram-mod,ngram-map-k4v"]),
]

SUMMARY = {}

for tag, spec_args in ARMS:
    print(f"=== ARM {tag}: {spec_args} ===", flush=True)
    proc = None
    logpath = None
    try:
        if not gate_wait(f"{tag}-pre"):
            print(f"ARM {tag}: GATE NEVER PASSED", flush=True)
            SUMMARY[tag] = {"error": "gate"}
            continue
        proc, logpath, healthy = launch(tag, spec_args)
        if not healthy:
            SUMMARY[tag] = {"error": "server unhealthy"}
            continue
        print(f"  GPU loaded: {gpu_mem()}; RAM free "
              f"{ram_free_gb():.1f} GB", flush=True)
        for fn, _new in TASKS:
            try:
                tk = http(BASE, "/tokenize",
                          {"content": FILES[fn]}, timeout=60)
                print(f"  file {fn}: "
                      f"{len(tk.get('tokens', []))} tokens",
                      flush=True)
            except Exception as e:
                print("  tokenize failed:", repr(e),
                      flush=True)
        rates = []
        tot_dn = 0
        tot_da = 0
        rows = {}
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
            tm, content = chat_sample(
                [{"role": "user", "content": prompt}], 2600)
            h = hashlib.sha256(
                content.encode()).hexdigest()[:12]
            pps = tm.get("predicted_per_second", 0.0)
            pn = tm.get("predicted_n", 0)
            pp = tm.get("prompt_per_second", 0.0)
            dn = tm.get("draft_n", None)
            da = tm.get("draft_n_accepted", None)
            rates.append(pps)
            if isinstance(dn, (int, float)):
                tot_dn += dn
            if isinstance(da, (int, float)):
                tot_da += da
            acc = (da / dn * 100.0) if dn else None
            rows[fn] = {"decode": pps, "n": pn,
                        "prompt_tps": pp, "draft_n": dn,
                        "draft_acc": da, "accept_pct": acc,
                        "out_chars": len(content),
                        "out_sha": h}
            print(f"  ARM {tag} task {fn}->{new}: decode "
                  f"{pps:.2f} tok/s ({pn} tok), prompt "
                  f"{pp:.1f} tok/s, draft_n={dn} "
                  f"accepted={da} "
                  f"accept={acc if acc is None else round(acc, 1)}"
                  f"%, out_chars={len(content)} out_sha={h}",
                  flush=True)
            g = gpu_mem()
            print(f"  ARM {tag} GPU after task: {g}",
                  flush=True)
            if g is not None and g[1] > TRIP_SHARED_MB:
                print(f"  !! SHARED TRIP in arm {tag}",
                      flush=True)
        mean = sum(rates) / len(rates) if rates else 0.0
        tot_acc = (tot_da / tot_dn * 100.0) if tot_dn else None
        SUMMARY[tag] = {"mean_decode": mean, "rates": rates,
                        "draft_n": tot_dn,
                        "draft_accepted": tot_da,
                        "accept_pct": tot_acc,
                        "tasks": rows,
                        "spec_args": spec_args}
        print(f"  ARM {tag} MEAN: decode {mean:.2f} tok/s; "
              f"draft {tot_da}/{tot_dn} accepted "
              f"({tot_acc if tot_acc is None else round(tot_acc, 1)}%)",
              flush=True)
    finally:
        kill_tree(proc, tag)
    time.sleep(10)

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
print("N5 GRID COMPLETION DONE", flush=True)
