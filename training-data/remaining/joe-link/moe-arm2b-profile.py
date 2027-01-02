# moe-arm2b-profile.py -- Arm 2B step 2: profile the 30B
# with the fork's --moe-layer-perf-out over the exact Arm 1
# battery (4 prompts, temp 0, 300 max tokens, ctx 16384).
# Perf file is snapshotted after EACH prompt (it may be
# cumulative; snapshots let us diff per-prompt counts).
# Then an on-PC parse: schema-adaptive hunt for per-expert
# count arrays, per-layer aggregates, full hotness table
# written to the Dropbox evidence folder + WORK dir.
# Server tree killed in finally. ASCII only.
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
WORK = r"D:\YourProject\moe-arm2"
FORK_DIR = os.path.join(WORK, "fork")
FORK_SERVER = os.path.join(FORK_DIR, "llama-server.exe")
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
MODEL = os.path.join(
    USER, ".lmstudio", "models", "lmstudio-community",
    "Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")
PERF_LIVE = os.path.join(WORK, "perf-30b-live.json")
EVID = r"D:\Dropbox\Dropbox\joe-link\arm2b-evidence"
PORT = 18102
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")
LOG = os.path.join(TMP, "moe-arm2b-fork-30b-server.log")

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


def kill_tree(pid):
    try:
        subprocess.run(["taskkill", "/PID", str(pid), "/T", "/F"],
                       capture_output=True, text=True, timeout=30)
        print(f"  tree killed (pid {pid})", flush=True)
    except Exception as e:
        print("  kill failed:", repr(e), flush=True)


def snapshot(dst):
    for attempt in range(6):
        try:
            shutil.copyfile(PERF_LIVE, dst)
            with open(dst, "r") as f:
                json.load(f)
            return os.path.getsize(dst)
        except Exception:
            time.sleep(2)
    return -1


print("=== OOM guard: LM Studio state ===", flush=True)
try:
    loaded = lm_loaded()
    print("LM loaded:", loaded if loaded else "(none)", flush=True)
    if loaded:
        print("ABORT: LM Studio not empty.", flush=True)
        sys.exit(0)
except Exception as e:
    print("LM check failed:", repr(e), "-- aborting.", flush=True)
    sys.exit(0)

os.makedirs(EVID, exist_ok=True)
if os.path.exists(PERF_LIVE):
    os.remove(PERF_LIVE)

env = dict(os.environ)
env["PATH"] = (FORK_DIR + os.pathsep + VENDOR_BIN + os.pathsep
               + env.get("PATH", ""))
args = [FORK_SERVER,
        "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "-c", "16384", "-ngl", "32", "-t", "12",
        "--moe-layer-perf-out", PERF_LIVE]
print("launch:", " ".join(args), flush=True)
proc = None
snaps = []
try:
    lf = open(LOG, "w")
    proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                            env=env, cwd=FORK_DIR)
    print("server pid:", proc.pid, flush=True)
    deadline = time.time() + 600
    healthy = False
    while time.time() < deadline:
        if proc.poll() is not None:
            print("SERVER EXITED EARLY, rc:", proc.returncode,
                  flush=True)
            break
        try:
            http(BASE, "/health", timeout=5)
            healthy = True
            break
        except Exception:
            time.sleep(5)
    if not healthy:
        print("NOT HEALTHY within 600s", flush=True)
        try:
            with open(LOG, "r", errors="replace") as f:
                for line in f.read().splitlines()[-30:]:
                    print("  LOG: " + line[:220], flush=True)
        except OSError:
            pass
        sys.exit(0)
    print("healthy; running battery (profile pass)", flush=True)
    for name, prompt in PROMPTS:
        t0 = time.time()
        r = http(BASE, "/v1/chat/completions",
                 {"messages": [{"role": "user", "content": prompt}],
                  "max_tokens": 300, "temperature": 0},
                 timeout=1800)
        dt = time.time() - t0
        out_tok = r.get("usage", {}).get("completion_tokens", 0)
        print(f"  {name}: {out_tok} tok in {dt:.1f}s "
              f"= {out_tok / dt if dt else 0:.2f} tok/s", flush=True)
        time.sleep(2)
        dst = os.path.join(WORK, f"perf-30b-{name}.json")
        sz = snapshot(dst)
        print(f"  snapshot {name}: {sz} bytes", flush=True)
        if sz > 0:
            snaps.append((name, dst))
            shutil.copyfile(dst, os.path.join(
                EVID, f"perf-30b-{name}.json"))
finally:
    if proc is not None:
        kill_tree(proc.pid)
    time.sleep(5)

print("\n=== PARSE ===", flush=True)
if not snaps:
    print("NO SNAPSHOTS -- parse skipped", flush=True)
    sys.exit(0)


def find_expert_counts(layer_obj, n_expert):
    """Hunt for a per-expert count array inside a layer object:
    a list of length n_expert of ints, or of dicts holding an
    int count-ish field. Returns list of ints or None."""
    def as_counts(lst):
        if len(lst) != n_expert:
            return None
        out = []
        for el in lst:
            if isinstance(el, int):
                out.append(el)
            elif isinstance(el, dict):
                val = None
                for k in ("count", "slots", "slots_total", "hits",
                          "calls", "total", "n", "activations"):
                    if k in el and isinstance(el[k], int):
                        val = el[k]
                        break
                if val is None:
                    return None
                out.append(val)
            else:
                return None
        return out

    for key, val in layer_obj.items():
        if isinstance(val, list):
            c = as_counts(val)
            if c is not None:
                return key, c
        elif isinstance(val, dict):
            for k2, v2 in val.items():
                if isinstance(v2, list):
                    c = as_counts(v2)
                    if c is not None:
                        return key + "." + k2, c
    return None, None


def layer_totals(data):
    """Return (per-layer totals list, counts matrix or None,
    count-field name). Totals from cold+hot slots fields."""
    layers = data.get("layers", [])
    totals = []
    matrix = []
    field = None
    n_exp = data.get("n_expert", 0)
    for lo in layers:
        tot = None
        for k in ("cold_slots_total", "slots_total", "total_slots"):
            if k in lo:
                tot = int(lo.get(k, 0)) + int(lo.get(
                    "hot_slots_total", 0))
                break
        if tot is None:
            tot = int(lo.get("calls", 0))
        totals.append(tot)
        key, counts = find_expert_counts(lo, n_exp)
        if counts is not None:
            field = key
            matrix.append(counts)
        else:
            matrix.append(None)
    return totals, matrix, field


datas = []
for name, path in snaps:
    with open(path, "r") as f:
        datas.append((name, json.load(f)))

last_name, last = datas[-1]
print("schema:", last.get("schema"), "| n_expert:",
      last.get("n_expert"), "| n_expert_used:",
      last.get("n_expert_used"), "| layers:",
      len(last.get("layers", [])), flush=True)
print("layer[0] keys:", sorted(last["layers"][0].keys()),
      flush=True)
totals, matrix, field = layer_totals(last)
print("expert-count field:", field, flush=True)
grand = sum(totals)
print(f"per-layer totals: min {min(totals)} max {max(totals)} "
      f"grand {grand}", flush=True)

# cumulative check: totals of first snapshot vs last
t0_totals, _, _ = layer_totals(datas[0][1])
print(f"first snapshot ({datas[0][0]}) grand total: "
      f"{sum(t0_totals)} -> cumulative: "
      f"{sum(t0_totals) < grand}", flush=True)

rows = []
for li, tot in enumerate(totals):
    counts = matrix[li] if li < len(matrix) else None
    if counts:
        srt = sorted(counts, reverse=True)
        distinct = sum(1 for c in counts if c > 0)
        top8 = sum(srt[:8]) / tot if tot else 0
        top16 = sum(srt[:16]) / tot if tot else 0
        top32 = sum(srt[:32]) / tot if tot else 0
        rows.append((li, tot, distinct, top8, top16, top32,
                     srt[0], srt[-1]))
    else:
        rows.append((li, tot, -1, 0, 0, 0, 0, 0))
print("L tot share% dist top8% top16% top32% maxE minE",
      flush=True)
for (li, tot, distinct, t8, t16, t32, mx, mn) in rows:
    print(f"{li} {tot} {100.0 * tot / grand if grand else 0:.2f} "
          f"{distinct} {100 * t8:.1f} {100 * t16:.1f} "
          f"{100 * t32:.1f} {mx} {mn}", flush=True)

# full table to evidence (per-layer per-expert counts)
table = {"schema": last.get("schema"),
         "n_expert": last.get("n_expert"),
         "n_expert_used": last.get("n_expert_used"),
         "count_field": field,
         "per_layer_totals": totals,
         "per_expert_counts": matrix,
         "per_prompt_snapshots": [n for n, _ in datas]}
tp = os.path.join(EVID, "hotness-table-30b.json")
with open(tp, "w") as f:
    json.dump(table, f)
print("hotness table written:", tp, flush=True)
shutil.copyfile(tp, os.path.join(WORK, "hotness-table-30b.json"))
print("ARM2B PROFILE DONE", flush=True)
