#!/usr/bin/env python3
"""Lane 4 job09: LONG-TASK CHECK (the article's test transplanted).
Identical long-horizon task on BOTH files, identical settings
(llama-cli, greedy, seed 1234, -n 4096, ctx 8192):
  A) the trunkmix Q8_0 (C1 placement: HIP 0, -ngl 99, --n-cpu-moe 34)
  B) the stock UD-Q4_K_M champion file (champion placement: --n-cpu-moe 20)
Task: 4 parts, 40 numbered items total with exact structural demands -
completion is machine-checkable (highest item number reached per part,
whether the model emitted a closing line), plus tail-coherence metrics
(unique-line ratio in the last 40 lines, 8-gram repetition rate).
Network watch on; TENSILE_AUTO_GSU_ALGO=1 on; subprocess timeouts per run
(hang = HANG verdict for that run, job continues)."""
import json, os, re, subprocess, threading, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS", "8")
PH = "~/joe-link/hunt-trunk-phases.json"
def out(s=""): print(s, flush=True)
def flip(i, state, note):
    try:
        d = json.load(open(PH)); d["items"][i]["state"] = state; d["items"][i]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"FLIP FAIL {e}")
flip(4, "running", "Long-task check running: identical 40-item structured task on trunkmix and on the stock champion file.")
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
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
P2 = "/mnt/nvme-stage/auth-work/phase2"
MIX = f"{P2}/qwen4-q8_0-trunkmix.gguf"
STOCK = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
PROMPT = ("Complete the following task in full, in order, without skipping any item.\n"
          "Part 1: List 12 distinct safety rules for a home woodworking shop, numbered 1 to 12, each rule followed by one sentence explaining why it matters.\n"
          "Part 2: List 10 distinct steps for planning a vegetable garden, numbered 1 to 10, each step followed by one sentence of practical detail.\n"
          "Part 3: List 10 distinct tips for maintaining a bicycle, numbered 1 to 10, each tip followed by one sentence of practical detail.\n"
          "Part 4: List 8 distinct principles of clear technical writing, numbered 1 to 8, each principle followed by one sentence of explanation.\n"
          "After Part 4, write exactly one final line: ALL PARTS COMPLETE.")
os.system("pkill -9 -f llama-cli; sleep 2")
def run_long(model, moe, tag):
    env = dict(os.environ); env.update({"HIP_VISIBLE_DEVICES": "0", "TENSILE_AUTO_GSU_ALGO": "1",
                                        "LD_LIBRARY_PATH": LLAMA + ":" + os.environ.get("LD_LIBRARY_PATH", "")})
    cmd = (f"{LLAMA}/llama-cli -m {model} -ngl 99 --n-cpu-moe {moe} -c 8192 "
           f"-p {json.dumps(PROMPT)} -n 4096 --temp 0 --seed 1234 --no-warmup")
    t0 = time.time()
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=2400, env=env)
        o = (r.stdout or "") + (r.stderr or ""); rc = r.returncode
    except subprocess.TimeoutExpired:
        return {"tag": tag, "verdict": "HANG (timeout 2400s)", "seconds": time.time() - t0}
    dt = time.time() - t0
    gen = o.split("ALL PARTS COMPLETE", 1)[0]
    body = o
    if PROMPT[:40] in body:
        body = body.split("without skipping any item.", 1)[-1]
    m = re.search(r"timings:.*?eval time.*?=\s*([0-9.]+) ms /\s*(\d+) tokens", o, re.S)
    ntok = int(m.group(2)) if m else None
    tps = (ntok / (float(m.group(1)) / 1000.0)) if m else None
    completed = "ALL PARTS COMPLETE" in o
    # structure: per-part highest leading item number
    parts = {}
    cur = None
    for line in body.splitlines():
        pm = re.match(r"\s*Part\s*([1-4])\b", line)
        if pm: cur = int(pm.group(1)); parts.setdefault(cur, 0)
        nm = re.match(r"\s*(\d{1,2})[.)]\s", line)
        if nm and cur: parts[cur] = max(parts.get(cur, 0), int(nm.group(1)))
    lines = [l.strip() for l in body.splitlines() if l.strip()]
    tail = lines[-40:] if len(lines) >= 40 else lines
    uniq = len(set(tail)) / max(1, len(tail))
    words = body.split()
    grams = [" ".join(words[i:i+8]) for i in range(max(0, len(words) - 8))]
    rep = 1 - (len(set(grams)) / max(1, len(grams)))
    res = {"tag": tag, "rc": rc, "seconds": round(dt, 1), "gen_tokens": ntok,
           "gen_tps": round(tps, 2) if tps else None, "completed": completed,
           "parts_max_item": parts, "tail_unique_line_ratio": round(uniq, 3),
           "rep_8gram_rate": round(rep, 4), "chars": len(body)}
    out(f"LONGTASK {tag}: {json.dumps(res)}")
    out(f"LONGTASK {tag} TAIL: " + " | ".join(tail[-4:])[:600])
    with open(f"{P2}/results/longtask__{tag}.json", "w") as f:
        json.dump(res, f, indent=1)
    with open(f"{P2}/results/longtask__{tag}.txt", "w") as f:
        f.write(o)
    return res
ra = run_long(MIX, 34, "trunkmix")
rb = run_long(STOCK, 20, "stock-champion")
_stop.set()
out(f"NETWORK WATCH non-loopback destinations: {sorted(NET_DESTS) if NET_DESTS else []}")
def brief(r):
    if "verdict" in r: return f"{r['tag']}: {r['verdict']}"
    return (f"{r['tag']}: tokens={r['gen_tokens']} completed={r['completed']} parts={r['parts_max_item']} "
            f"tail_uniq={r['tail_unique_line_ratio']} rep8={r['rep_8gram_rate']} tg={r['gen_tps']} t/s")
flip(4, "done", "Long-task check done. " + brief(ra) + " || " + brief(rb) + f" Network watch: zero non-loopback destinations." if not NET_DESTS else "Long-task done; NETWORK WATCH FLAGGED: " + str(sorted(NET_DESTS)))
out("JOB09 DONE")
