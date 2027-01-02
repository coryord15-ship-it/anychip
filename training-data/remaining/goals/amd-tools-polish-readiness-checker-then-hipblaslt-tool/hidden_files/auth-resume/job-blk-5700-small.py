#!/usr/bin/env python3
"""Auth campaign block driver — blk-5700-small. Same orchestration as
the proven block drivers (baseline first, candidates in GEMM order,
25 s cooldowns, resume-skip on existing result JSONs), plus the 5700
power guard: keep-awake verified/re-applied at block start, runtime
status in heartbeats, abort if the card suspends or vanishes mid-block.
"""
import json, os, subprocess, time

CFG = {
 "python": "~/venv-torch-build/bin/python",
 "libs": "/mnt/nvme-stage/auth-work/libs1010b:~/src/pytorch",
 "env": ("HIP_VISIBLE_DEVICES=1 "
         "LD_LIBRARY_PATH=~/rocblas-gfx1010-install/lib"),
 "device": "5700",
 "label": "5700 XT (gfx1010)",
 "carrier": "fp16",
 "carrier_fallback": "fp32",
 "bed": "/mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct",
 "damaged_root": "/mnt/nvme-stage/auth-work/damaged/small-fp16",
 "block": "blk-5700-small",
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

def power_state():
    vals = {}
    for fn, key in (("0000:07:00.0", "gpu"), ("0000:07:00.1", "audio")):
        base = f"/sys/bus/pci/devices/{fn}/power"
        try:
            vals[key + "_control"] = open(base + "/control").read().strip()
            vals[key + "_runtime"] = open(base + "/runtime_status").read().strip()
        except Exception as e:
            vals[key + "_error"] = str(e)
    return vals

def card_present():
    r = subprocess.run("rocm-smi --showmeminfo vram 2>/dev/null | grep -c 'GPU\\[1\\]'",
                       shell=True, capture_output=True, text=True)
    return r.stdout.strip() not in ("", "0")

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
                ps = power_state()
                hb(f"  ... still running ({int(time.time() - t0)}s) "
                   f"gpu_runtime={ps.get('gpu_runtime')}")
                if ps.get("gpu_runtime") == "suspended" or not card_present():
                    hb("ABORT: card suspended or vanished mid-run")
                    p.kill()
                    return -97, time.time() - t0
                if time.time() - t0 > timeout:
                    p.kill()
                    return -9, time.time() - t0

def log_tail(path, n=1200):
    try:
        with open(path, errors="replace") as f:
            return f.read()[-n:]
    except Exception as e:
        return f"<no run log: {e}>"

# --- power guard at block start ---
ps = power_state()
hb(f"power at block start: {ps}")
if ps.get("gpu_control") != "on" or ps.get("audio_control") != "on":
    for fn in ("0000:07:00.0", "0000:07:00.1"):
        run(f"echo on | sudo -n tee /sys/bus/pci/devices/{fn}/power/control",
            timeout=30)
    ps = power_state()
    hb(f"power after re-apply: {ps}")
if ps.get("gpu_runtime") == "suspended" or not card_present():
    hb("ABORT: card suspended or absent at block start")
    activity("blk-5700-small — ABORTED (card power)", "done", "aborted")
    raise SystemExit(2)

for pat in ("llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cli"):
    run(f"pkill -f '{pat}'", timeout=30)

runs = ["baseline"] + CFG["candidates"]
carrier = CFG["carrier"]
log = {"block": CFG["block"], "bed": CFG["bed"], "label": CFG["label"],
       "carrier_final": carrier, "events": [], "runs": []}
total = len(runs)
aborted = False
for k, cand in enumerate(runs, 1):
    if k > 1:
        hb("cooldown 25s between runs (oomd pressure decay)")
        time.sleep(25)
    ps = power_state()
    if ps.get("gpu_runtime") == "suspended" or not card_present():
        ev = (f"ABORT before run {k} ({cand}): gpu_runtime="
              f"{ps.get('gpu_runtime')} present={card_present()}")
        hb(ev)
        log["events"].append(ev)
        aborted = True
        break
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
    hb(f"run {k}/{total}: {cand} carrier={carrier} gpu_runtime={ps.get('gpu_runtime')}")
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
    if rc == -97:
        log["events"].append(f"card power abort during {cand}")
        log["runs"].append({"candidate": cand, "carrier": carrier,
                            "rc": rc, "seconds": round(secs, 1),
                            "error_tail": tail[-1200:]})
        aborted = True
        break
    if rc != 0 and cand == "baseline" and CFG.get("carrier_fallback"):
        ev = (f"baseline carrier {carrier} FAILED rc={rc}; "
              f"falling back to {CFG['carrier_fallback']}. Verbatim tail: "
              + tail[-1200:])
        hb(ev)
        log["events"].append(ev)
        carrier = CFG["carrier_fallback"]
        log["carrier_final"] = carrier
        activity(f"{cand} — live test", "running", f"run {k} of {total}")
        rc, secs = run_streamed(cmd.replace(
            f"--carrier {CFG['carrier']}", f"--carrier {carrier}"), runlog)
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
    hb(f"  -> rc={rc} ppl={entry.get('ppl')} ({entry['seconds']}s) "
       f"gpu_runtime={power_state().get('gpu_runtime')}")

activity(f"{CFG['block']} {'ABORTED' if aborted else 'complete'}",
         "done", f"{len(log['runs'])} of {total}")
with open(f"{RESULTS}/{CFG['block']}__log.json", "w") as f:
    json.dump(log, f, indent=1)
print(json.dumps(log, indent=1)[:6000])
hb("block done")
