# moe-arm2-run.py -- Arm 2 placement runs on the vendor ROCm
# llama-server (standalone), Qwen3-Coder-30B-A3B Q4_K_M.
#
# Budget anchor (from GGUF parse): experts 17.56 GB total
# (48 stacks, ~366 MB mean), dense 1.07 GB. Arm 1 (LM Studio
# ratio 0.7) ~= 34 full layers on GPU ~= 13.2 GB of weights.
# Both arms below target ~13.1-13.2 GB of GPU-resident weight:
#   A) cache arm: all dense on GPU + --cpu-moe (all experts
#      CPU) + --moe-cache-mib 11500 (engine LRU expert cache
#      = dynamic measured-hot placement). Battery x2: pass 1
#      is the measurement (cache learns), pass 2 is the
#      learned placement in effect.
#   B) split arm: all dense on GPU + experts of layers 0-14
#      on CPU via -ot (15 stacks CPU, 33 GPU) -- Arm 1's
#      positional choice for experts, dense moved to GPU.
# Battery identical to Arm 1: same 4 prompts, temp 0,
# 300 max tokens, client wall-time tok/s. -c 16384, -t 12.
# Hard health deadlines; every server tree killed in finally.
# ASCII only.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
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
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")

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


def log_lines(path, keys, cap=60):
    try:
        with open(path, "r", errors="replace") as f:
            lines = f.read().splitlines()
    except OSError as e:
        print("  (log unreadable:", e, ")", flush=True)
        return
    n = 0
    for line in lines:
        low = line.lower()
        if any(k in low for k in keys):
            print("  LOG: " + line[:240], flush=True)
            n += 1
            if n >= cap:
                print("  LOG: ... (cap)", flush=True)
                break


def run_arm(label, extra_args, logname):
    print(f"\n########## ARM: {label} ##########", flush=True)
    logpath = os.path.join(TMP, logname)
    env = dict(os.environ)
    env["PATH"] = (BACKEND + os.pathsep + VENDOR_BIN + os.pathsep
                   + env.get("PATH", ""))
    args = [os.path.join(BACKEND, "llama-server.exe"),
            "-m", MODEL, "--host", "127.0.0.1", "--port", str(PORT),
            "-c", "16384", "-ngl", "99", "-t", "12"] + extra_args
    print("launch:", " ".join(args), flush=True)
    proc = None
    results = {}
    try:
        lf = open(logpath, "w")
        proc = subprocess.Popen(
            args, stdout=lf, stderr=subprocess.STDOUT,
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
            log_lines(logpath, ("error", "failed", "alloc", "moe",
                                "offload", "buffer"))
            return None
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
                print(f"  pass{p} {name}: {out_tok} tok in "
                      f"{dt:.1f}s = {tps:.2f} tok/s", flush=True)
            mean = sum(x[3] for x in rows) / len(rows)
            results[f"pass{p}"] = (rows, mean)
            print(f"  pass{p} MEAN: {mean:.2f} tok/s", flush=True)
        log_lines(logpath, ("offloaded", "buffer size",
                            "moe cache", "moe_cache", "cache hit",
                            "cache miss", "experts"))
        return results
    finally:
        if proc is not None:
            kill_tree(proc.pid)
        time.sleep(5)


print("=== OOM guard: LM Studio state ===", flush=True)
try:
    loaded = lm_loaded()
    print("LM loaded:", loaded if loaded else "(none)", flush=True)
    if loaded:
        print("ABORT: LM Studio not empty.", flush=True)
        sys.exit(0)
except Exception as e:
    print("LM state check failed:", repr(e), "-- proceeding only "
          "if port 1298 is down entirely is NOT assumed; aborting.",
          flush=True)
    sys.exit(0)

ot_pattern = (r"blk\.(0|1|2|3|4|5|6|7|8|9|10|11|12|13|14)"
              r"\.ffn_(gate|up|down)_exps\.weight=CPU")
cache = run_arm("A cache (--cpu-moe + moe-cache 11500 MiB)",
                ["--cpu-moe", "--moe-cache-mib", "11500",
                 "-lv", "4"],
                "moe-arm2-cache-server.log")
split = run_arm("B split (-ot experts of layers 0-14 on CPU)",
                ["-ot", ot_pattern],
                "moe-arm2-split-server.log")

print("\n===== SUMMARY =====", flush=True)
for label, res in (("A cache", cache), ("B split", split)):
    if res:
        for p, (_, mean) in res.items():
            print(f"{label} {p}: MEAN {mean:.2f} tok/s", flush=True)
    else:
        print(f"{label}: FAILED", flush=True)
print("Arm 1 reference: 30.15 tok/s (LM Studio, ratio 0.7)",
      flush=True)
print("ARM2 RUN DONE", flush=True)
