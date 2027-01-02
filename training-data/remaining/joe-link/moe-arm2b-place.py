# moe-arm2b-place.py -- Arm 2B step 3: hotness-driven
# placement. Ranking (declared): expert stacks ranked by
# measured firing share from the fork profile (battery
# cumulative); per-layer totals are near-tied by construction
# (top-8 x tokens), so ties break by top-32 concentration
# DESC (hottest core stays resident). Coldest stacks are
# exiled to CPU until GPU weight bytes <= Arm B's exact GPU
# bytes (dense + stacks 15-47, same GGUF parse). Dense all
# GPU. Battery x2 on the mainline vendor ROCm llama-server,
# identical route/settings to Arm B. Placement decision
# saved for Arm 2C. ASCII only.
import json
import os
import re
import struct
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
WORK = r"D:\YourProject\moe-arm2"
EVID = r"D:\Dropbox\Dropbox\joe-link\arm2b-evidence"
BACKEND = os.path.join(
    USER, ".lmstudio", "extensions", "backends",
    "llama.cpp-win-x86_64-amd-rocm-avx2-2.83.0")
VENDOR_BIN = os.path.join(
    USER, ".lmstudio", "extensions", "backends", "vendor",
    "win-llama-rocm-vendor-v6", "bin")
MODEL = os.path.join(
    USER, ".lmstudio", "models", "lmstudio-community",
    "Qwen3-Coder-30B-A3B-Instruct-GGUF",
    "Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf")
PERF = os.path.join(WORK, "perf-30b-chat.json")
PLACE_JSON = os.path.join(WORK, "arm2b-placement.json")
PORT = 18103
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")
LOG = os.path.join(TMP, "moe-arm2b-place-server.log")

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


# ---------- GGUF parse: exact per-layer expert stack bytes --
def read_str(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return f.read(n).decode("utf-8", "replace")


def skip_value(f, vtype):
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1,
             10: 8, 11: 8, 12: 8}
    if vtype == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        f.seek(n, 1)
    elif vtype == 9:
        etype = struct.unpack("<I", f.read(4))[0]
        n = struct.unpack("<Q", f.read(8))[0]
        if etype == 8:
            for _ in range(n):
                ln = struct.unpack("<Q", f.read(8))[0]
                f.seek(ln, 1)
        else:
            f.seek(sizes[etype] * n, 1)
    else:
        f.seek(sizes[vtype], 1)


def gguf_layout(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        struct.unpack("<I", f.read(4))[0]
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        alignment = 32
        for _ in range(n_kv):
            key = read_str(f)
            vtype = struct.unpack("<I", f.read(4))[0]
            if key == "general.alignment" and vtype == 5:
                alignment = struct.unpack("<I", f.read(4))[0]
            else:
                skip_value(f, vtype)
        tensors = []
        for _ in range(n_tensors):
            name = read_str(f)
            n_dims = struct.unpack("<I", f.read(4))[0]
            struct.unpack("<" + "Q" * n_dims, f.read(8 * n_dims))
            struct.unpack("<I", f.read(4))[0]
            offset = struct.unpack("<Q", f.read(8))[0]
            tensors.append((offset, name))
        pos = f.tell()
    data_start = (pos + alignment - 1) // alignment * alignment
    fsize = os.path.getsize(path)
    tensors.sort()
    sizes = {}
    for i, (off, name) in enumerate(tensors):
        if i + 1 < len(tensors):
            sizes[name] = tensors[i + 1][0] - off
        else:
            sizes[name] = fsize - (data_start + off)
    exp_re = re.compile(r"blk\.(\d+)\.ffn_(gate|up|down)_exps"
                        r"\.weight")
    per_layer = {}
    dense = 0
    for name, sz in sizes.items():
        m = exp_re.match(name)
        if m:
            per_layer[int(m.group(1))] = \
                per_layer.get(int(m.group(1)), 0) + sz
        else:
            dense += sz
    return per_layer, dense


per_layer_bytes, dense_bytes = gguf_layout(MODEL)
layers = sorted(per_layer_bytes)
print(f"GGUF: {len(layers)} expert layers, experts total "
      f"{sum(per_layer_bytes.values()) / 1e9:.2f} GB, dense "
      f"{dense_bytes / 1e9:.2f} GB", flush=True)
armB_gpu = dense_bytes + sum(per_layer_bytes[l]
                             for l in layers if l >= 15)
print(f"Arm B GPU weight bytes (target): {armB_gpu / 1e9:.3f} GB",
      flush=True)

# ---------- profile: firing share + concentration ----------
with open(PERF, "r") as f:
    perf = json.load(f)
totals = {}
top32 = {}
for lo in perf["layers"]:
    li = int(lo["layer"])
    counts = [0] * perf["n_expert"]
    for eid, cnt in lo["experts"]:
        counts[int(eid)] = int(cnt)
    tot = sum(counts)
    totals[li] = tot
    srt = sorted(counts, reverse=True)
    top32[li] = (sum(srt[:32]) / tot) if tot else 0.0
grand = sum(totals.values())
print(f"profile: grand selections {grand}; per-layer totals "
      f"min {min(totals.values())} max {max(totals.values())}",
      flush=True)

# rank hottest-first: share desc, then top32 desc
ranked = sorted(layers,
                key=lambda l: (-totals[l], -top32[l], l))
# exile coldest-first until GPU <= Arm B target
gpu_bytes = dense_bytes + sum(per_layer_bytes.values())
cpu_layers = []
for l in reversed(ranked):
    if gpu_bytes <= armB_gpu:
        break
    cpu_layers.append(l)
    gpu_bytes -= per_layer_bytes[l]
cpu_layers.sort()
print("ranking (hottest first) and placement:", flush=True)
print("L total share% top32% stackMB dest", flush=True)
for l in ranked:
    dest = "CPU" if l in cpu_layers else "GPU"
    print(f"{l} {totals[l]} {100.0 * totals[l] / grand:.3f} "
          f"{100 * top32[l]:.1f} "
          f"{per_layer_bytes[l] / 1e6:.1f} {dest}", flush=True)
print(f"CPU layers ({len(cpu_layers)}): {cpu_layers}", flush=True)
print(f"Arm 2B GPU weight bytes: {gpu_bytes / 1e9:.3f} GB "
      f"(Arm B: {armB_gpu / 1e9:.3f} GB)", flush=True)

decision = {"cpu_layers": cpu_layers,
            "gpu_weight_gb": round(gpu_bytes / 1e9, 3),
            "armB_gpu_weight_gb": round(armB_gpu / 1e9, 3),
            "dense_gb": round(dense_bytes / 1e9, 3),
            "per_layer_totals": {str(k): v for k, v in
                                 totals.items()},
            "per_layer_top32": {str(k): round(v, 4) for k, v in
                                top32.items()},
            "per_layer_stack_mb": {str(k): round(
                per_layer_bytes[k] / 1e6, 1) for k in layers}}
with open(PLACE_JSON, "w") as f:
    json.dump(decision, f, indent=1)
os.makedirs(EVID, exist_ok=True)
with open(os.path.join(EVID, "arm2b-placement.json"), "w") as f:
    json.dump(decision, f, indent=1)
print("placement saved:", PLACE_JSON, flush=True)

# ---------- battery on mainline ROCm server -----------------
print("\n=== OOM guard: LM Studio state ===", flush=True)
try:
    loaded = lm_loaded()
    print("LM loaded:", loaded if loaded else "(none)", flush=True)
    if loaded:
        print("ABORT: LM Studio not empty.", flush=True)
        sys.exit(0)
except Exception as e:
    print("LM check failed:", repr(e), "-- aborting.", flush=True)
    sys.exit(0)

pat = (r"blk\.(" + "|".join(str(l) for l in cpu_layers) +
       r")\.ffn_(gate|up|down)_exps\.weight=CPU")
env = dict(os.environ)
env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN + os.pathsep
               + env.get("PATH", ""))
args = [os.path.join(BACKEND, "llama-server.exe"),
        "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
        "-c", "16384", "-ngl", "99", "-t", "12",
        "-ot", pat]
print("launch:", " ".join(args), flush=True)
proc = None
try:
    lf = open(LOG, "w")
    proc = subprocess.Popen(args, stdout=lf, stderr=subprocess.STDOUT,
                            env=env, cwd=BACKEND)
    print("server pid:", proc.pid, flush=True)
    deadline = time.time() + 420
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
            time.sleep(4)
    if not healthy:
        print("NOT HEALTHY within 420s", flush=True)
        sys.exit(0)
    print("healthy; running battery x2", flush=True)
    for p in (1, 2):
        rows = []
        for name, prompt in PROMPTS:
            t0 = time.time()
            r = http(BASE, "/v1/chat/completions",
                     {"messages": [{"role": "user",
                                     "content": prompt}],
                      "max_tokens": 300, "temperature": 0},
                     timeout=1200)
            dt = time.time() - t0
            out_tok = r.get("usage", {}).get(
                "completion_tokens", 0)
            tps = out_tok / dt if dt > 0 else 0
            rows.append((name, out_tok, dt, tps))
            print(f"  pass{p} {name}: {out_tok} tok in {dt:.1f}s "
                  f"= {tps:.2f} tok/s", flush=True)
        mean = sum(x[3] for x in rows) / len(rows)
        print(f"  pass{p} MEAN: {mean:.2f} tok/s", flush=True)
    try:
        with open(LOG, "r", errors="replace") as f:
            for line in f.read().splitlines():
                low = line.lower()
                if any(k in low for k in ("offloaded", "buffer size",
                                          "model size")):
                    print("  LOG: " + line[:220], flush=True)
    except OSError:
        pass
finally:
    if proc is not None:
        kill_tree(proc.pid)
    time.sleep(5)
print("ARM2B PLACE DONE", flush=True)
