# batch2-ngram.py -- Batch 2 arm 2 (Bob #21):
# --spec-type ngram-mod on/off, b12843 llama-server,
# Q3 full GPU, -c 32768, --jinja. Workload: 3
# "rename the function and return the whole file"
# tasks on ~1,500-token code files, temp 0, plus 1
# ordinary chat prompt per arm as control.
# Compare server-reported decode tok/s + draft
# acceptance lines from the server log.
# Gate before each fresh server. ASCII only.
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

# ---------------- code file templates ---------------
# Each block is realistic Python; repeated with an
# index suffix until the file is ~1,500 tokens.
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


def chat(messages, max_tokens, timeout=1200):
    r = http(BASE, "/v1/chat/completions",
             {"messages": messages,
              "max_tokens": max_tokens,
              "temperature": 0}, timeout=timeout)
    content = ""
    try:
        content = r["choices"][0]["message"]["content"]
    except Exception:
        pass
    return r.get("timings"), content


def run_arm(label, extra_args):
    if not gate_wait(f"ngram-{label}"):
        print(f"ARM {label}: GATE NEVER PASSED", flush=True)
        return None
    logpath = os.path.join(TMP, f"batch2-ngram-{label}.log")
    args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
            "--port", str(PORT), "-c", "16384", "-ctk", "q8_0", "-ctv", "q8_0",
            "-t", "12", "-np", "1", "-ngl", "99",
            "-fa", "1", "--jinja"] + extra_args
    print(f"ARM {label} launch:", " ".join(args), flush=True)
    proc = None
    results = {}
    try:
        lf = open(logpath, "w")
        proc = subprocess.Popen(args, stdout=lf,
                                stderr=subprocess.STDOUT,
                                cwd=VK)
        deadline = time.time() + 420
        healthy = False
        while time.time() < deadline:
            if proc.poll() is not None:
                print(f"ARM {label}: SERVER EXITED EARLY "
                      f"rc={proc.returncode}", flush=True)
                break
            try:
                http(BASE, "/health", timeout=5)
                healthy = True
                break
            except Exception:
                time.sleep(4)
        print(f"ARM {label} healthy: {healthy}", flush=True)
        if not healthy:
            return None
        # token counts of the three files
        for fn, _new in TASKS:
            try:
                tk = http(BASE, "/tokenize",
                          {"content": FILES[fn]}, timeout=60)
                print(f"ARM {label} file {fn}: "
                      f"{len(tk.get('tokens', []))} tokens",
                      flush=True)
            except Exception as e:
                print("tokenize failed:", repr(e), flush=True)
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
            t, content = chat(
                [{"role": "user", "content": prompt}], 2600)
            h = hashlib.sha256(
                content.encode()).hexdigest()[:12]
            print(f"ARM {label} task {fn}->{new}: "
                  f"timings={t} out_chars={len(content)} "
                  f"out_sha={h}", flush=True)
            results[f"{fn}->{new}"] = (t, len(content), h)
            g = gpu_mem()
            print(f"ARM {label} GPU after task: {g}",
                  flush=True)
            if g is not None and g[1] > TRIP_SHARED_MB:
                print(f"ARM {label}: SHARED TRIP -- "
                      "spill, arm results suspect",
                      flush=True)
        t, content = chat(
            [{"role": "user",
              "content": "Explain what a hash map is in "
                         "two sentences."}], 300)
        print(f"ARM {label} CONTROL chat: timings={t} "
              f"out_chars={len(content)}", flush=True)
        results["control"] = (t, len(content), None)
    finally:
        if proc is not None:
            subprocess.run(["taskkill", "/PID", str(proc.pid),
                            "/T", "/F"], capture_output=True,
                           text=True, timeout=30)
            print(f"ARM {label}: server tree killed",
                  flush=True)
        time.sleep(5)
    # draft-acceptance lines from the server log
    try:
        with open(logpath, encoding="utf-8",
                  errors="replace") as f:
            lines = f.read().splitlines()
        hits = [ln for ln in lines
                if any(k in ln.lower() for k in
                       ("accept", "draft", "speculative",
                        "ngram"))]
        print(f"ARM {label}: log lines re draft/spec: "
              f"{len(hits)}", flush=True)
        for ln in hits[-30:]:
            print("   log|", ln.rstrip()[:220], flush=True)
    except Exception as e:
        print("log read failed:", repr(e), flush=True)
    print(f"ARM {label} final GPU:", gpu_mem(), flush=True)
    return results


base = run_arm("base16k", [])
time.sleep(10)
spec = run_arm("ngram16k", ["--spec-type", "ngram-mod"])

print("=== ngram-mod comparison ===", flush=True)
for key in [f"{a}->{b}" for a, b in TASKS] + ["control"]:
    bt = base.get(key) if base else None
    st = spec.get(key) if spec else None
    b = bt[0].get("predicted_per_second") if bt and bt[0] else None
    s = st[0].get("predicted_per_second") if st and st[0] else None
    print(f"  {key}: base={b} ngram={s}", flush=True)
    if b and s:
        print(f"    speedup: {s / b:.2f}x", flush=True)
print("BATCH2-NGRAM2 DONE", flush=True)
