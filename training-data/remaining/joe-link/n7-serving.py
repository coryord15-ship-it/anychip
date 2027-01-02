# n7-serving.py -- N7: is the Lemonade depth
# collapse a real SERVING bug or a llama-bench
# artifact? Per build: start llama-server
# (-c 16384, q8_0 KV, FA on, flags identical to
# E2), then drive ONE continuous conversation
# whose context grows turn by turn to ~14K
# tokens, logging per-turn prompt-eval and
# decode rates from the server timings. The
# server is NEVER restarted between depths.
# Depth per turn = cumulative KV context
# (prev depth + this turn's prompt_n), so the
# decode of each turn is measured at a known
# context. Bob's line: decode at ~8K in-server
# < 100 tok/s = serving bug.
# Clean-machine gate before each server start
# (RAM free > 8 GB pre-launch, per Bob's gate).
# Mid-run discard rule: shared GPU > 1500 MB
# (spill), RAM free < 5 GB (exhaustion), or RAM
# free falling > 1.5 GB below the post-load
# reading (a mid-run state change). NOTE: the
# Lemonade server's own static host footprint
# (~13.1 GB) takes free RAM from ~20 GB to
# ~7.1 GB at load on today's baseline -- that
# is the normal loaded state (E2 ran clean at
# 8.8-8.9 GB free on a higher baseline), not a
# mid-run degradation, so the trip watches for
# change/exhaustion/spill, not the static level.
# ASCII only.
import json
import os
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

Q3 = (r"~\.lmstudio\models\unsloth"
      r"\Qwen3-Coder-30B-A3B-Instruct-GGUF"
      r"\Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL.gguf")
PORT = 18099
BASE = f"http://127.0.0.1:{PORT}"
LM = "http://127.0.0.1:1298"
TMP = os.environ.get("TEMP", r"C:\Windows\Temp")

BUILDS = [
    ("b1391", r"D:\YourProject\moe-arm2\lemonade-b1391"),
    ("b1392", r"D:\YourProject\moe-arm2\lemonade-b1392"),
]

GATE_RAM_MIN_GB = 8.0
GATE_SHARED_MAX_MB = 400.0
GATE_DED_MAX_MB = 2500.0
TRIP_SHARED_MB = 1500.0
TRIP_RAM_MIN_GB = 5.0
TRIP_RAM_DROP_GB = 1.5

USER_TOKENS_TARGET = 1300
GEN_TOKENS = 150
N_TURNS = 12

FILLER_A = (
    "The harbour town kept its records in a long "
    "ledger bound in green cloth, and every spring "
    "the clerk copied the winter's entries into a "
    "second book so that the harbourmaster could "
    "compare the tides, the catches, and the "
    "repairs to the breakwater year by year. ")
FILLER_B = (
    "On the hill above the town stood a signal "
    "station with a flag pole, a brass telescope, "
    "and a shelf of charts that smelled of salt "
    "and lamp oil. The keeper logged every ship "
    "that passed the point and noted the weather "
    "in a hand so steady it never changed in "
    "forty years of service. ")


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


def llama_procs():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "Get-Process llama-server,llama-bench "
         "-ErrorAction SilentlyContinue | "
         "ForEach-Object { $_.Id }"],
        capture_output=True, text=True, timeout=60)
    return (r.stdout or "").strip()


def gate(tag):
    ok = True
    loaded = lm_loaded()
    ram = ram_free_gb()
    gpu = gpu_mem()
    procs = llama_procs()
    print(f"  GATE[{tag}]: LM loaded: "
          f"{loaded if loaded else '(none)'}; RAM free "
          f"{ram:.1f} GB; GPU (ded, shared MB): {gpu}; "
          f"llama procs: {procs or '(none)'}",
          flush=True)
    if loaded:
        ok = False
    if ram <= GATE_RAM_MIN_GB:
        ok = False
    if gpu is None or gpu[1] > GATE_SHARED_MAX_MB \
            or gpu[0] > GATE_DED_MAX_MB:
        ok = False
    if procs:
        ok = False
    print(f"  GATE[{tag}]: {'PASS' if ok else 'FAIL'}",
          flush=True)
    return ok


def gate_wait(tag, tries=6):
    for i in range(tries):
        if gate(f"{tag}#{i + 1}"):
            return True
        time.sleep(25)
    return False


def tokenize(text):
    r = http(BASE, "/tokenize", {"content": text},
             timeout=120)
    return len(r.get("tokens", []))


def make_filler(seed, target_tokens):
    base = FILLER_A if seed % 2 == 0 else FILLER_B
    text = (f"Record section {seed}. " + base * 4)
    n = tokenize(text)
    if n == 0:
        return text
    reps = max(1, int(target_tokens / n))
    text = (f"Record section {seed}. " + base * 4 * reps)
    n = tokenize(text)
    # trim by whole base blocks to get near target
    while n > target_tokens + 120:
        text = text[: -len(base)]
        n = tokenize(text)
    return text


def chat_turn(messages):
    r = http(BASE, "/v1/chat/completions",
             {"messages": messages,
              "max_tokens": GEN_TOKENS,
              "temperature": 0},
             timeout=1200)
    tm = r.get("timings", {}) or {}
    content = ""
    try:
        content = r["choices"][0]["message"]["content"] or ""
    except Exception:
        pass
    return tm, content


def find_server(root):
    build = os.path.join(root, "build")
    if not os.path.isdir(build):
        return None
    for dirpath, _dirs, files in os.walk(build):
        if "llama-server.exe" in files:
            return os.path.join(dirpath,
                                "llama-server.exe")
    return None


def run_build(tag, root):
    server = find_server(root)
    if server is None:
        print(f"===== BUILD {tag}: llama-server.exe "
              f"NOT FOUND under {root} -- skipped",
              flush=True)
        return None
    bdir = os.path.dirname(server)
    for attempt in (1, 2):
        print(f"===== BUILD {tag} attempt {attempt} "
              f"=====", flush=True)
        print(f"  server: {server}", flush=True)
        if not gate_wait(f"{tag}-pre"):
            print(f"  BUILD {tag}: GATE NEVER PASSED, "
                  "build aborted", flush=True)
            return None
        logpath = os.path.join(
            TMP, f"n7-{tag}-a{attempt}.log")
        env = dict(os.environ)
        env["PATH"] = (bdir + os.pathsep
                       + env.get("PATH", ""))
        args = [server, "-m", Q3, "--host", "127.0.0.1",
                "--port", str(PORT), "-c", "16384",
                "-t", "12", "-np", "1", "-ngl", "99",
                "-fa", "1", "-ctk", "q8_0",
                "-ctv", "q8_0"]
        print("  launch:", " ".join(args), flush=True)
        proc = None
        degraded = False
        result = {"tag": tag, "attempt": attempt,
                  "turns": []}
        try:
            lf = open(logpath, "w")
            proc = subprocess.Popen(
                args, stdout=lf, stderr=subprocess.STDOUT,
                env=env, cwd=bdir)
            print("  server pid:", proc.pid, flush=True)
            deadline = time.time() + 420
            healthy = False
            while time.time() < deadline:
                if proc.poll() is not None:
                    print("  SERVER EXITED EARLY, rc:",
                          proc.returncode, flush=True)
                    break
                try:
                    http(BASE, "/health", timeout=5)
                    healthy = True
                    break
                except Exception:
                    time.sleep(4)
            if not healthy:
                print("  NOT HEALTHY within 420s; "
                      "log tail:", flush=True)
                try:
                    lf.flush()
                    with open(logpath,
                             errors="replace") as f:
                        print(f.read()[-3000:],
                              flush=True)
                except OSError:
                    pass
                return None
            g = gpu_mem()
            result["gpu_loaded"] = g
            result["ram_loaded"] = ram_free_gb()
            print(f"  healthy; GPU loaded: {g}; RAM "
                  f"free {result['ram_loaded']:.1f} GB",
                  flush=True)
            # version line from the log
            try:
                lf.flush()
                with open(logpath, errors="replace") as f:
                    for line in f:
                        if "version" in line.lower() \
                                and ("build" in line.lower()
                                     or "llama" in line.lower()):
                            print("   |", line.rstrip()[:200],
                                  flush=True)
                            break
            except OSError:
                pass
            # warmup (unscored, tiny)
            tm, _ = chat_turn(
                [{"role": "user",
                  "content": "Say OK."}])
            print(f"  warmup: decode "
                  f"{tm.get('predicted_per_second', 0):.2f}"
                  " tok/s", flush=True)
            # the measured conversation: a NEW session
            # is not possible on one slot without a
            # restart; the warmup added ~10 tokens,
            # negligible and counted via prompt_n
            # bookkeeping below (ctx starts at 0 and
            # accumulates ONLY the measured turns;
            # the warmup's few tokens sit in the same
            # slot KV -- noted in the report).
            messages = []
            ctx = 0
            for turn in range(1, N_TURNS + 1):
                filler = make_filler(
                    turn, USER_TOKENS_TARGET)
                user_msg = (
                    filler
                    + f"\n\nEnd of record section "
                      f"{turn}. In one or two "
                      f"sentences, summarise what "
                      f"section {turn} describes.")
                messages.append(
                    {"role": "user",
                     "content": user_msg})
                tm, content = chat_turn(messages)
                pn = tm.get("prompt_n", 0)
                pp = tm.get("prompt_per_second", 0.0)
                dn = tm.get("predicted_n", 0)
                dp = tm.get("predicted_per_second", 0.0)
                ctx = ctx + pn
                depth_at_decode = ctx
                ctx = ctx + dn
                g = gpu_mem()
                ram_now = ram_free_gb()
                row = {"turn": turn,
                       "prompt_n": pn,
                       "prompt_tok_s": pp,
                       "depth": depth_at_decode,
                       "pred_n": dn,
                       "decode_tok_s": dp,
                       "gpu": g,
                       "ram_free": ram_now}
                result["turns"].append(row)
                print(f"  turn {turn}: depth "
                      f"{depth_at_decode} tok; prompt_n "
                      f"{pn} @ {pp:.1f} tok/s; decode "
                      f"{dn} tok @ {dp:.2f} tok/s; "
                      f"GPU {g}; RAM {ram_now:.1f}",
                      flush=True)
                messages.append(
                    {"role": "assistant",
                     "content": content})
                ram_floor = max(
                    TRIP_RAM_MIN_GB,
                    result.get("ram_loaded", 99.0)
                    - TRIP_RAM_DROP_GB)
                if (g is not None
                        and g[1] > TRIP_SHARED_MB) \
                        or ram_now < ram_floor:
                    degraded = True
                    result["degraded_at"] = turn
                    print("  !! MACHINE STATE DEGRADED "
                          "mid-run (shared GPU trip, "
                          "RAM exhaustion, or RAM drop "
                          f"> {TRIP_RAM_DROP_GB} GB "
                          "below post-load)", flush=True)
                    break
            result["gpu_after"] = gpu_mem()
            result["ram_after"] = ram_free_gb()
        finally:
            if proc is not None:
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid),
                     "/T", "/F"], capture_output=True,
                    text=True, timeout=30)
                print("  tree killed", flush=True)
            time.sleep(8)
        if degraded:
            print(f"  BUILD {tag} attempt {attempt} "
                  "DISCARDED (machine state)",
                  flush=True)
            result["discarded"] = True
            if attempt == 1:
                time.sleep(20)
                continue
            return result
        return result
    return None


print("=== guard ===", flush=True)
loaded = lm_loaded()
print("LM loaded:", loaded if loaded else "(none)",
      flush=True)
if loaded:
    print("ABORT: LM Studio not empty.", flush=True)
    sys.exit(0)

results = {}
for tag, root in BUILDS:
    results[tag] = run_build(tag, root)

print("=== final state ===", flush=True)
print("llama procs left:", llama_procs() or "(none)",
      flush=True)
print("LM loaded:", lm_loaded() or "(none)",
      flush=True)
print("RAM free (GB):", ram_free_gb(), flush=True)
print("GPU (ded, shared MB):", gpu_mem(), flush=True)

print("=== SUMMARY ===", flush=True)
for tag, _root in BUILDS:
    res = results.get(tag)
    if res is None:
        print(f"  {tag}: NO RESULT", flush=True)
        continue
    turns = res["turns"]
    near8 = min(turns,
                key=lambda r: abs(r["depth"] - 8192),
                default=None)
    near14 = min(turns,
                 key=lambda r: abs(r["depth"] - 14336),
                 default=None)
    print(f"  {tag}: discarded="
          f"{res.get('discarded', False)}", flush=True)
    for r in turns:
        print(f"    turn {r['turn']}: depth "
              f"{r['depth']}, decode "
              f"{r['decode_tok_s']:.2f} tok/s",
              flush=True)
    if near8:
        print(f"    NEAR 8K: turn {near8['turn']} "
              f"depth {near8['depth']} decode "
              f"{near8['decode_tok_s']:.2f} tok/s",
              flush=True)
    if near14:
        print(f"    NEAR 14K: turn {near14['turn']} "
              f"depth {near14['depth']} decode "
              f"{near14['decode_tok_s']:.2f} tok/s",
              flush=True)
print("N7 SERVING DONE", flush=True)
