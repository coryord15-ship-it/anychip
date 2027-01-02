#!/usr/bin/env python3
"""Auth campaign block driver — blk-cpu-small (full clean rerun; the
first attempt was cancelled mid-run-1 by the Dec 12 full stop and left
no result JSONs). Desktop headroom rule (main chat, Dec 12 10:48 PM):
this driver nices itself (children inherit) and caps the runner's
OMP/MKL threads at 8 of 12 cores; the cap is recorded in the block log.
"""
import json, os, subprocess, time

os.nice(10)

CFG = {
 "python": "~/venv-torch62/bin/python",
 "libs": "/mnt/nvme-stage/auth-work/libs",
 "env": "OMP_NUM_THREADS=8 MKL_NUM_THREADS=8",
 "device": "cpu",
 "label": "9900X3D (cpu)",
 "carrier": "fp32",
 "bed": "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct",
 "damaged_root": "/mnt/nvme-stage/auth-work/damaged/small",
 "block": "blk-cpu-small",
 "candidates": [
  "f16_e4m11",
  "blk_int8el_b16_fp16",
  "B8-X2",
  "B8-X1",
  "blk_f8_e4m3_b32_fp16",
  "blk_int4el_b16_fp16",
  "B4-X1",
  "F4-X1"
 ]
}
RUNNER = "/mnt/nvme-stage/auth-work/runner.py"
RESULTS = "/mnt/nvme-stage/auth-work/results"
ACT = "~/joe-link/activity.json"
os.makedirs(RESULTS, exist_ok=True)

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def activity(working_on, state, progress=None):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": CFG["label"], "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state,
                       "progress": progress}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

def run(cmd, timeout=3300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=timeout)
    return r.returncode, (r.stdout + r.stderr)

def run_streamed(cmd, logpath, timeout=3300):
    t0 = time.time()
    with open(logpath, "w") as lf:
        p = subprocess.Popen(cmd, shell=True, stdout=lf,
                             stderr=subprocess.STDOUT, text=True)
        while True:
            try:
                return p.wait(timeout=30), time.time() - t0
            except subprocess.TimeoutExpired:
                hb(f"  ... still running ({int(time.time() - t0)}s)")
                if time.time() - t0 > timeout:
                    p.kill()
                    return -9, time.time() - t0

def log_tail(path, n=1200):
    try:
        with open(path, errors="replace") as f:
            return f.read()[-n:]
    except Exception as e:
        return f"<no run log: {e}>"

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli"):
    run(f"pkill -f '{pat}'", timeout=30)

runs = ["baseline"] + CFG["candidates"]
carrier = CFG["carrier"]
log = {"block": CFG["block"], "bed": CFG["bed"], "label": CFG["label"],
       "carrier_final": carrier, "events": [], "runs": [],
       "headroom": {"omp_threads": 8, "mkl_threads": 8, "nice": 10}}
total = len(runs)
for k, cand in enumerate(runs, 1):
    if k > 1:
        hb("cooldown 25s between runs (oomd pressure decay)")
        time.sleep(25)
    activity(f"{cand} — live test", "running", f"run {k} of {total}")
    out = f"{RESULTS}/{CFG['block']}__{cand}.json"
    if cand != "baseline" and CFG.get("damaged_root"):
        bed = f"{CFG['damaged_root']}/{cand}"
        skipq = " --skip-quantize"
    else:
        bed = CFG["bed"]
        skipq = ""
    cmd = (f"{CFG['env']} PYTHONPATH={CFG['libs']} {CFG['python']} {RUNNER} "
           f"--bed {bed} --device {CFG['device']} "
           f"--carrier {carrier} --candidate {cand}{skipq} --out {out}")
    hb(f"run {k}/{total}: {cand} carrier={carrier}")
    runlog = f"{RESULTS}/{CFG['block']}__{cand}.runlog"
    if os.path.exists(out):
        hb("  -> skipped, result already on staging (resume)")
        with open(out) as f:
            res = json.load(f)
        log["runs"].append({"candidate": cand, "carrier": res["carrier"],
                            "rc": 0, "seconds": res["seconds"],
                            "ppl": res["ppl"],
                            "vram_peak_bytes": res["vram_peak_bytes"],
                            "device_total_bytes": res["device_total_bytes"],
                            "resumed": True})
        continue
    rc, secs = run_streamed(cmd, runlog)
    tail = log_tail(runlog)
    entry = {"candidate": cand, "carrier": carrier, "rc": rc,
             "seconds": round(secs, 1)}
    if rc == 0 and os.path.exists(out):
        with open(out) as f:
            res = json.load(f)
        entry["ppl"] = res["ppl"]
        entry["vram_peak_bytes"] = res["vram_peak_bytes"]
        entry["device_total_bytes"] = res["device_total_bytes"]
    else:
        entry["error_tail"] = tail[-1200:]
    log["runs"].append(entry)
    hb(f"  -> rc={rc} ppl={entry.get('ppl')} ({entry['seconds']}s)")

activity(f"{CFG['block']} complete", "done", f"{total} of {total}")
with open(f"{RESULTS}/{CFG['block']}__log.json", "w") as f:
    json.dump(log, f, indent=1)
print(json.dumps(log, indent=1)[:6000])
hb("block done")
