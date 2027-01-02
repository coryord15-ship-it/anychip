import json, os, re, subprocess, sys, threading, time, datetime

HOME = os.path.expanduser("~")
HD = os.path.join(HOME, "qtip-hands")
PHASES = "~/joe-link/opt-hands-phases.json"
SCRATCH_DIR = os.path.join(HD, "scratch")
SCRATCH_FILE = os.path.join(SCRATCH_DIR, "qtip-hands-smoke.txt")
LOG = os.path.join(HD, "hands-log.jsonl")

def now():
    return datetime.datetime.now().strftime("%Y-%m-%d %I:%M:%S %p")

def run(cmd, timeout=120, cwd=None):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=timeout, cwd=cwd)
    return r.returncode, (r.stdout or "") + (r.stderr or "")

def set_phase(idx, state, note=None):
    try:
        d = json.load(open(PHASES))
        d["items"][idx]["state"] = state
        if note:
            d["items"][idx]["note"] = note
        d["updated"] = datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
        open(PHASES, "w").write(json.dumps(d, ensure_ascii=False) + "\n")
        print(f"PHASE item {idx+1} -> {state}", flush=True)
    except Exception as e:
        print("PHASE UPDATE FAILED", e, flush=True)

def vram():
    rc, out = run("rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[|Used Memory' | head -20", 60)
    return out.strip()

set_phase(3, "running", "Smoke test running: load once, 3 asks, unload, verify down.")
print("SMOKE START", now(), flush=True)
print("=== VRAM BEFORE LOAD ===\n" + vram(), flush=True)
rc, out = run("pgrep -x llama-server || echo NONE; ss -tln 2>/dev/null | grep :8080 || echo PORT_FREE", 30)
print("PRE-LOAD CHECK:", out.strip(), flush=True)
assert "PORT_FREE" in out, "port 8080 not free before load -- ABORT"

log_offset = os.path.getsize(LOG) if os.path.exists(LOG) else 0
up_time = down_time = None
net_hits = set()
net_stop = threading.Event()

def netwatch():
    while not net_stop.is_set():
        try:
            rc, out = run("ss -tnp 2>/dev/null | grep llama-server", 15)
            for line in out.splitlines():
                m = re.findall(r"(\d+\.\d+\.\d+\.\d+):(\d+)", line)
                if len(m) >= 2:
                    remote = m[1][0]
                    if not (remote.startswith("127.") or remote == "0.0.0.0"):
                        net_hits.add(line.strip())
        except Exception:
            pass
        net_stop.wait(5)

answers = {}
tool_calls_seen = []
try:
    print("=== LOADING Q-TIP (champion profile via qtip-up.sh) ===", flush=True)
    t0 = time.time()
    rc, out = run("bash qtip-up.sh", timeout=1200, cwd=HD)
    print(out[-2500:], flush=True)
    assert rc == 0, "qtip-up.sh failed"
    up_time = now()
    print("QTIP_UP_AT", up_time, f"(load took {time.time()-t0:.0f}s)", flush=True)
    print("=== VRAM AFTER LOAD ===\n" + vram(), flush=True)

    threading.Thread(target=netwatch, daemon=True).start()

    asks = [
        ("gpu", "What GPU is in this system, how much VRAM does it have, how much is used right now, and what temperature is it at? Use your system_status tool to check -- do not guess."),
        ("list", "List the contents of the folder ~/qtip-hands and tell me the names of the files in it. Use your list_dir tool."),
        ("write", "Make the folder ~/qtip-hands/scratch if it does not exist, then create a file at ~/qtip-hands/scratch/qtip-hands-smoke.txt containing exactly this text: HANDS SMOKE TEST OK -- then read the file back with your read_file tool and tell me exactly what it says."),
    ]
    for key, q in asks:
        print(f"=== ASK[{key}] ===", flush=True)
        t0 = time.time()
        try:
            rc, out = run(f"python3 hands.py --ask {json.dumps(q)}", timeout=900, cwd=HD)
            answers[key] = out.strip()
            print(f"ANSWER[{key}] ({time.time()-t0:.0f}s):", out.strip()[:1500], flush=True)
        except subprocess.TimeoutExpired:
            answers[key] = "TIMEOUT"
            print(f"ANSWER[{key}]: TIMEOUT after 900s", flush=True)

    # evidence: tool calls actually made during this smoke window
    try:
        with open(LOG) as f:
            f.seek(log_offset)
            for line in f:
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("kind") == "tool_call":
                    tool_calls_seen.append(ev["data"].get("name"))
    except OSError as e:
        print("LOG READ FAILED", e, flush=True)
    print("TOOL_CALLS_SEEN", tool_calls_seen, flush=True)

    if os.path.isfile(SCRATCH_FILE):
        content = open(SCRATCH_FILE).read()
        print("SCRATCH_FILE_CONTENT", repr(content), flush=True)
    else:
        print("SCRATCH_FILE_CONTENT MISSING", flush=True)
finally:
    net_stop.set()
    print("=== NETWORK WATCH (non-loopback connections from llama-server) ===", flush=True)
    print("NET_HITS", list(net_hits) if net_hits else "NONE", flush=True)
    print("=== UNLOADING Q-TIP ===", flush=True)
    try:
        rc, out = run("bash qtip-down.sh", timeout=180, cwd=HD)
        print(out[-1200:], flush=True)
    except Exception as e:
        print("DOWN SCRIPT ERROR", e, flush=True)
    down_time = now()
    print("QTIP_DOWN_AT", down_time, flush=True)

time.sleep(5)
rc, out = run("pgrep -x llama-server || echo NO_LLAMA_SERVER; ss -tln 2>/dev/null | grep :8080 || echo PORT_8080_FREE", 30)
print("POST-DOWN CHECK:", out.strip(), flush=True)
print("=== VRAM AFTER UNLOAD ===\n" + vram(), flush=True)

# cleanup scratch
try:
    if os.path.isfile(SCRATCH_FILE):
        os.remove(SCRATCH_FILE)
    if os.path.isdir(SCRATCH_DIR) and not os.listdir(SCRATCH_DIR):
        os.rmdir(SCRATCH_DIR)
    print("SCRATCH_CLEANED", not os.path.exists(SCRATCH_FILE), flush=True)
except Exception as e:
    print("SCRATCH CLEANUP NOTE", e, flush=True)

need = {"gpu": "system_status", "list": "list_dir", "write": "write_file", "readback": "read_file"}
got = set(tool_calls_seen)
verdict = ("system_status" in got and "list_dir" in got and "write_file" in got and "read_file" in got
           and "PORT_8080_FREE" in out)
print("SMOKE_VERDICT", "PASS" if verdict else "PARTIAL", flush=True)
set_phase(3, "done" if verdict else "failed",
          f"Smoke test {'PASS' if verdict else 'PARTIAL'}: tool calls {tool_calls_seen}; Q-tip up {up_time}, down {down_time}; network watch {'clean' if not net_hits else 'HITS: ' + str(list(net_hits))}.")
set_phase(4, "done" if verdict else "running", "Record written by Joe from the smoke evidence." if verdict else "Record pending -- smoke was partial.")
print("[done] qtip-hands-04-smoke")
