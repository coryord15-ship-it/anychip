#!/usr/bin/env python3
# build_t4.py -- generate t4-loop-split.py by lifting
# the exact N6 session content (FILE_A, FILE_B,
# TOOL_STATUS, TRACEBACK, TEST_OUT, TURNS) out of
# n6-agent-loop.py and wrapping it in T4 machinery
# (device-pinned launches, combo vs control arms,
# no GGML_VK_DISABLE_MMVQ anywhere).
import re

SRC = "~/workspace/joe-link/n6-agent-loop.py"
DST = "~/workspace/joe-link/t4-loop-split.py"

with open(SRC) as f:
    src = f.read()

start = src.index("FILE_A = ")
end = src.index("\ndef http(")
block = src[start:end].rstrip() + "\n"

header = '''# t4-loop-split.py -- Bob batch #17, T4: split the
# agent-loop drop. Confirm 2 rode MMVQ-off and the
# ngram combo together (183.36 vs N6 192.88); this
# run separates them. The EXACT N6 5-turn session
# (turns lifted verbatim from n6-agent-loop.py),
# stacked b12843 server: -c 16384 -ctk q8_0
# -ctv q8_0 -t 12 -np 1 -ngl 99 -fa 1
# --ubatch-size 2048 --jinja, --device Vulkan0
# pinned (T1), temp 0.7 / top-p 0.8 / top-k 20,
# max 500 tok/turn. NO GGML_VK_DISABLE_MMVQ --
# the server env is scrubbed of every GGML_VK_*
# key and the scrub is asserted in the log.
# Arms (fresh server + gate each):
#   pass1-combo    --spec-type ngram-mod,ngram-map-k4v
#   pass1-control  --spec-type ngram-mod
#   pass2-control  --spec-type ngram-mod   (reversed)
#   pass2-combo    --spec-type ngram-mod,ngram-map-k4v
# Bob's readout: combo within ~2% of control ->
# the drop was MMVQ-off, combo stays in the daily
# recipe; combo ~4%+ below control -> combo is
# rewrites-only, agent/chat use plain ngram-mod.
# ASCII only.
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

VK = r"D:\\YourProject\\moe-arm2\\vulkan-official\\b12843"
SERVER = os.path.join(VK, "llama-server.exe")
Q3 = (r"~\\.lmstudio\\models\\unsloth"
      r"\\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
LM = "http://127.0.0.1:1298"
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
TMP = os.environ.get("TEMP", r"C:\\Windows\\Temp")
TRIP_SHARED_MB = 1500.0
DEVICE = "Vulkan0"

'''

machinery = '''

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
        return float((r.stdout or "0").strip()
                     .replace(",", ""))
    except ValueError:
        return -1.0


def gpu_mem():
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\\\GPU Adapter Memory(*)\\\\"
             "Dedicated Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\\\GPU Adapter Memory(*)\\\\"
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


def llama_procs():
    r = subprocess.run(["tasklist"], capture_output=True,
                       text=True, timeout=60)
    low = (r.stdout or "").lower()
    return [n for n in ("llama-bench.exe", "llama-server.exe",
                        "llama-cli.exe") if n in low]


def gate(tag):
    try:
        loaded = lm_loaded()
    except Exception as e:
        loaded = f"ERR {e!r}"
    ram = ram_free_gb()
    gpu = gpu_mem()
    procs = llama_procs()
    ok = (loaded == [] and ram > 8.0 and not procs
          and gpu is not None and gpu[1] <= 1500.0
          and gpu[0] <= 3000.0)
    print(f"  GATE[{tag}]: LM loaded: {loaded}; RAM free "
          f"{ram:.1f} GB; GPU agg (ded, shr MB): {gpu}; "
          f"procs: {procs or '(none)'} -> "
          f"{'PASS' if ok else 'FAIL'}", flush=True)
    return ok


def gate_wait(tag, tries=8):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(20)
    return False


def clean_env():
    env = dict(os.environ)
    removed = [k for k in list(env)
               if k.startswith("GGML_VK")
               or k.startswith("GGML_CUDA")]
    for k in removed:
        del env[k]
    assert "GGML_VK_DISABLE_MMVQ" not in env
    return env, removed


def launch(spec_type, tag):
    logpath = os.path.join(TMP, f"t4-{tag}.log")
    args = [SERVER, "-m", Q3, "--host", "127.0.0.1",
            "--port", str(PORT), "-c", "16384",
            "-ctk", "q8_0", "-ctv", "q8_0",
            "-t", "12", "-np", "1", "-ngl", "99",
            "-fa", "1",
            "--ubatch-size", "2048",
            "--device", DEVICE,
            "--spec-type", spec_type,
            "--jinja"]
    env, removed = clean_env()
    print(f"LAUNCH[{tag}]: {' '.join(args)}", flush=True)
    print(f"  env scrubbed GGML keys: {removed or '(none)'}; "
          f"GGML_VK_DISABLE_MMVQ present: "
          f"{'GGML_VK_DISABLE_MMVQ' in env}", flush=True)
    lf = open(logpath, "w")
    proc = subprocess.Popen(args, stdout=lf,
                            stderr=subprocess.STDOUT,
                            cwd=VK, env=env)
    print("  server pid:", proc.pid, flush=True)
    deadline = time.time() + 420
    healthy = False
    while time.time() < deadline:
        if proc.poll() is not None:
            print(f"  SERVER EXITED EARLY "
                  f"rc={proc.returncode}", flush=True)
            break
        try:
            http(BASE, "/health", timeout=5)
            healthy = True
            break
        except Exception:
            time.sleep(4)
    print("  healthy:", healthy, flush=True)
    return proc, logpath, healthy


def kill_tree(proc):
    if proc is not None:
        subprocess.run(["taskkill", "/PID", str(proc.pid),
                        "/T", "/F"], capture_output=True,
                       text=True, timeout=30)
        print("  server tree killed", flush=True)
    time.sleep(8)


PROMPT_EVAL_RE = re.compile(
    r"prompt eval time\\s*=\\s*([\\d.]+) ms /\\s*(\\d+) tokens")
EVAL_RE = re.compile(
    r"(?<!prompt )eval time\\s*=\\s*([\\d.]+) ms /\\s*(\\d+) tokens")


def log_size(logpath):
    try:
        return os.path.getsize(logpath)
    except OSError:
        return 0


def log_since(logpath, pos):
    try:
        with open(logpath, encoding="utf-8",
                  errors="replace") as f:
            f.seek(pos)
            return f.read(), f.tell()
    except OSError:
        return "", pos


def run_session(tag, spec_type):
    """One fresh server + the exact N6 5-turn loop.
    Returns the N6-style aggregate dict or None."""
    if not gate_wait(f"{tag}-pre"):
        print(f"ARM {tag}: GATE NEVER PASSED", flush=True)
        return None
    proc, logpath, healthy = launch(spec_type, tag)
    results = []
    agg = None
    try:
        if not healthy:
            return None
        print(f"  GPU loaded: {gpu_mem()}; RAM free "
              f"{ram_free_gb():.1f} GB", flush=True)
        messages = []
        for idx, (name, user_text) in enumerate(TURNS, 1):
            messages.append({"role": "user",
                             "content": user_text})
            pos = log_size(logpath)
            payload = {
                "messages": messages,
                "max_tokens": 500,
                "temperature": 0.7,
                "top_p": 0.8,
                "top_k": 20,
            }
            r = http(BASE, "/v1/chat/completions",
                     payload, timeout=1200)
            content = ""
            try:
                content = r["choices"][0]["message"]["content"]
            except Exception:
                pass
            tm = r.get("timings") or {}
            time.sleep(1.0)
            seg, _ = log_since(logpath, pos)
            pe = PROMPT_EVAL_RE.findall(seg)
            ev = EVAL_RE.findall(seg)
            processed = int(pe[-1][1]) if pe else None
            prompt_n = tm.get("prompt_n")
            cache_n = tm.get("cache_n")
            if cache_n is None and prompt_n is not None \\
                    and processed is not None:
                cache_n = prompt_n - processed
            row = {
                "turn": idx, "name": name,
                "prompt_n": prompt_n,
                "cache_n": cache_n,
                "processed": processed,
                "prompt_ms": tm.get("prompt_ms"),
                "prompt_per_second":
                    tm.get("prompt_per_second"),
                "predicted_n": tm.get("predicted_n"),
                "predicted_ms": tm.get("predicted_ms"),
                "predicted_per_second":
                    tm.get("predicted_per_second"),
                "draft_n": tm.get("draft_n"),
                "draft_n_accepted":
                    tm.get("draft_n_accepted"),
                "out_chars": len(content),
                "reply_head": content[:120].replace(
                    "\\n", " "),
            }
            results.append(row)
            print(f"  TURN {idx} {name}: {json.dumps(row)}",
                  flush=True)
            messages.append({"role": "assistant",
                             "content": content})
            g = gpu_mem()
            ram_now = ram_free_gb()
            print(f"    after turn {idx}: GPU {g}; RAM free "
                  f"{ram_now:.1f} GB", flush=True)
            if (g is not None and g[1] > TRIP_SHARED_MB):
                print("    !! SHARED TRIP", flush=True)
        tot_pred_n = sum(r["predicted_n"] or 0
                         for r in results)
        tot_pred_ms = sum(r["predicted_ms"] or 0
                          for r in results)
        tot_prompt_n = sum(r["prompt_n"] or 0
                           for r in results)
        tot_cache = sum(r["cache_n"] or 0 for r in results)
        tot_prompt_ms = sum(r["prompt_ms"] or 0
                            for r in results)
        agg = {
            "tag": tag, "spec_type": spec_type,
            "turns": len(results),
            "total_predicted_n": tot_pred_n,
            "total_predicted_ms": round(tot_pred_ms, 1),
            "session_decode_tok_s": round(
                tot_pred_n / (tot_pred_ms / 1000.0), 2)
                if tot_pred_ms else None,
            "total_prompt_n": tot_prompt_n,
            "total_cache_n": tot_cache,
            "cache_share_pct": round(
                100.0 * tot_cache / tot_prompt_n, 1)
                if tot_prompt_n else None,
            "total_prompt_ms": round(tot_prompt_ms, 1),
            "per_turn_decode": [
                r["predicted_per_second"] for r in results],
        }
        print(f"ARM {tag} AGGREGATE: {json.dumps(agg)}",
              flush=True)
    finally:
        kill_tree(proc)
    time.sleep(5)
    return agg


print(f"FILE_A chars={len(FILE_A)} FILE_B chars={len(FILE_B)}",
      flush=True)
ARMS = [
    ("pass1-combo", "ngram-mod,ngram-map-k4v"),
    ("pass1-control", "ngram-mod"),
    ("pass2-control", "ngram-mod"),
    ("pass2-combo", "ngram-mod,ngram-map-k4v"),
]
RESULTS = []
for tag, spec in ARMS:
    print(f"\\n=== ARM {tag} (spec: {spec}) ===", flush=True)
    RESULTS.append(run_session(tag, spec))

print("\\n=== T4 READOUT ===", flush=True)
combo = [r["session_decode_tok_s"] for r in RESULTS
         if r and "ngram-map-k4v" in r["spec_type"]]
ctrl = [r["session_decode_tok_s"] for r in RESULTS
        if r and r["spec_type"] == "ngram-mod"]
summary = {"combo_runs": combo, "control_runs": ctrl}
if combo and ctrl:
    cm = sum(combo) / len(combo)
    km = sum(ctrl) / len(ctrl)
    diff_pct = 100.0 * (cm - km) / km
    summary.update({
        "combo_mean": round(cm, 2),
        "control_mean": round(km, 2),
        "combo_vs_control_pct": round(diff_pct, 2)})
    print(f"combo mean {cm:.2f} vs control mean {km:.2f} "
          f"-> {diff_pct:+.2f}%", flush=True)
    if diff_pct >= -2.0:
        print("CASE 1: combo within ~2% of control -> the "
              "confirm-2 drop came from MMVQ-off; combo "
              "stays in the daily recipe.", flush=True)
        summary["case"] = 1
    elif diff_pct <= -4.0:
        print("CASE 2: combo ~4%+ below control -> combo "
              "is rewrites-only; agent/chat use plain "
              "ngram-mod.", flush=True)
        summary["case"] = 2
    else:
        print("GRAY ZONE: combo between 2% and 4% below "
              "control; neither of Bob's cases strictly "
              "fires. Numbers stand as measured.",
              flush=True)
        summary["case"] = "gray"
print("SUMMARY_JSON:", json.dumps(
    {"arms": RESULTS, "readout": summary}), flush=True)

print("\\n=== final state ===", flush=True)
print("llama procs:", llama_procs() or "(none)", flush=True)
try:
    print("LM loaded:", lm_loaded() or "(none)", flush=True)
except Exception as e:
    print("LM check failed:", repr(e), flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU agg (ded, shr MB):", gpu_mem(), flush=True)
print("T4 LOOP SPLIT DONE", flush=True)
'''

out = header + block + machinery
with open(DST, "w") as f:
    f.write(out)
print(f"wrote {DST}: {len(out)} bytes")
