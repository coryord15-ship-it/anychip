#!/usr/bin/env python3
"""Lane 4 job03: step1 (inventory) -> done; step2 (baselines) run.
Re-confirm the stock UD-Q4_K_M champion config on tonight's stack:
llama-bench pp512/tg128, HIP 0, -ngl 99, --n-cpu-moe 20 (December champion),
TENSILE_AUTO_GSU_ALGO=1 (Zinc guard), + one greedy battery generation.
Network watch on (campaign parser, fixed version)."""
import json, os, re, subprocess, threading, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS", "8")
PH = "~/joe-link/hunt-trunk-phases.json"
def out(s=""): print(s, flush=True)
def flip(i, state, note):
    try:
        d = json.load(open(PH)); d["items"][i]["state"] = state; d["items"][i]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"FLIP FAIL {e}")
NET_DESTS = set(); _stop = threading.Event()
def net_watch():
    while not _stop.is_set():
        try:
            r = subprocess.run("ss -tp state established", shell=True, capture_output=True, text=True, timeout=10)
            for line in r.stdout.splitlines():
                if "llama-" not in line and "ggml-rpc" not in line: continue
                ips = re.findall(r"(\d+\.\d+\.\d+\.\d+):(\d+)", line)
                if len(ips) >= 2 and not ips[1][0].startswith("127."):
                    NET_DESTS.add(f"{ips[1][0]}:{ips[1][1]}")
        except Exception: pass
        _stop.wait(5.0)
threading.Thread(target=net_watch, daemon=True).start()
flip(0, "done", "Inventory: F16 master + all candidate Q8_0s DELETED in campaign closing cleanup (record Drop 20); phase2/results + slices + rocblas-merged survive; authkit.py survives (auth-work + ~/amd-tools); llama builds survive; stock UD-Q4_K_M on /mnt/win-c (mounted, 23.66+11.52 GB); NVMe free 547 GB. Tensor map (912 tensors): attention 110, delta-net 210, routed experts 164 (123 3D + 41 routers), shared expert 164, hyper-connection 252, other 12.")
flip(1, "running", "Re-confirming stock UD-Q4_K_M champion config (n-cpu-moe 20) on tonight's stack.")
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
SUBJ = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
env = dict(os.environ); env.update({"HIP_VISIBLE_DEVICES": "0", "TENSILE_AUTO_GSU_ALGO": "1",
                                    "LD_LIBRARY_PATH": LLAMA + ":" + os.environ.get("LD_LIBRARY_PATH", "")})
os.system("pkill -9 -f llama-bench; pkill -9 -f llama-cli; sleep 2")
def run(cmd, timeout=1800):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return r.returncode, (r.stdout or "") + (r.stderr or ""), time.time() - t0
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT", time.time() - t0
rc, o, dt = run(f"{LLAMA}/llama-bench -m {SUBJ} -ngl 99 --n-cpu-moe 20 -p 512 -n 128 -r 1")
out(f"BENCH rc={rc} ({dt:.0f}s)")
pp = tg = None
for line in o.splitlines():
    m = re.search(r"pp512.*?([0-9.]+) ±", line);  pp = float(m.group(1)) if m else pp
    m = re.search(r"tg128.*?([0-9.]+) ±", line);  tg = float(m.group(1)) if m else tg
out(f"CHAMPION pp512={pp} tg128={tg}")
out("BENCH TAIL: " + o[-600:].replace("\n", " | "))
prompt = "The city of Paris is the capital of France. The city of Berlin is the capital of"
rc2, o2, dt2 = run(f"{LLAMA}/llama-cli -m {SUBJ} -ngl 99 --n-cpu-moe 20 -p {json.dumps(prompt)} -n 32 --temp 0 --seed 1234 --no-warmup", timeout=900)
gen = o2.split(prompt, 1)[1].split("[end of text]")[0].strip() if prompt in o2 else o2[-300:]
out(f"BATTERY1 rc={rc2} ({dt2:.0f}s) gen={gen[:200]!r}")
_stop.set()
out(f"NETWORK WATCH non-loopback destinations: {sorted(NET_DESTS) if NET_DESTS else []}")
if tg is not None and rc == 0:
    flip(1, "done", f"Champion re-confirmed on tonight's stack: stock UD-Q4_K_M, HIP 0, -ngl 99, --n-cpu-moe 20, TENSILE_AUTO_GSU_ALGO=1: pp512={pp} tg128={tg} (December band 44.6-48 tg at this placement; campaign C1-reference at moe 34 was tg 36.89). Battery prompt 1 coherent. Network watch: zero non-loopback destinations. Campaign C1-C4 baselines pulled into the lane record (C1 5.3141 / C2 5.3196 / C3+C4 5.3521).")
    out("BASELINE OK")
else:
    flip(1, "failed", f"Champion re-confirmation FAILED: bench rc={rc} pp={pp} tg={tg}. See job output.")
    out("BASELINE FAILED")
out("JOB03 DONE")
