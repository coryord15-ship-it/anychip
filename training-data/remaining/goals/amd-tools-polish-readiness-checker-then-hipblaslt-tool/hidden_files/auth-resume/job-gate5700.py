#!/usr/bin/env python3
"""5700 route gate: power-state guard + baseline sanity on the solved
route (from-source torch 2.9.1 + HIP_VISIBLE_DEVICES=1 + R1 rocBLAS).
One baseline run end-to-end (load + perplexity + generate) must pass
before the block driver fires."""
import json, os, subprocess, time

WORK = "/mnt/nvme-stage/auth-work"
ACT = "~/joe-link/activity.json"
LABEL = "5700 XT (gfx1010)"
PY = "~/venv-torch-build/bin/python"
PP = f"{WORK}/libs1010b:~/src/pytorch"
ENV = ("HIP_VISIBLE_DEVICES=1 "
       "LD_LIBRARY_PATH=~/rocblas-gfx1010-install/lib")
OUT = f"{WORK}/results/diag5700__baseline.json"

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def activity(working_on, state, progress=None):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": LABEL, "working_on": working_on,
                       "started": time.strftime("%I:%M %p"), "state": state,
                       "progress": progress}, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

def sh(cmd, timeout=120):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                       timeout=timeout)
    return r.returncode, (r.stdout + r.stderr).strip()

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

activity("route gate — baseline sanity", "running", "power check")
ps = power_state()
hb(f"power at gate start: {ps}")
for fn in ("0000:07:00.0", "0000:07:00.1"):
    ctl = ps.get("gpu_control" if fn.endswith(".0") else "audio_control")
    if ctl != "on":
        hb(f"control for {fn} is {ctl!r} — re-applying keep-awake")
        rc, out = sh(f"echo on | sudo -n tee /sys/bus/pci/devices/{fn}/power/control")
        hb(f"re-apply rc={rc} out={out}")
ps = power_state()
hb(f"power after guard: {ps}")
if ps.get("gpu_runtime") == "suspended":
    hb("ABORT: card reads suspended after keep-awake re-apply")
    activity("route gate — ABORTED (card suspended)", "done", "aborted")
    raise SystemExit(2)

rc, out = sh("rocm-smi --showmeminfo vram 2>&1 | grep -A1 'GPU\\[1\\]'")
hb(f"rocm-smi GPU[1]: {out}")

if not os.path.exists(f"{WORK}/authkit.py"):
    rc, out = sh(f"cp ~/amd-tools/authkit.py {WORK}/authkit.py")
    hb(f"authkit copied into auth-work rc={rc}")

activity("route gate — baseline sanity", "running", "baseline run")
cmd = (f"{ENV} PYTHONPATH={PP} {PY} {WORK}/runner.py "
       f"--bed /mnt/nvme-stage/auth-models/Qwen2.5-3B-Instruct "
       f"--device 5700 --carrier fp16 --candidate baseline --out {OUT}")
hb("starting baseline runner")
t0 = time.time()
with open(f"{WORK}/results/diag5700__baseline.runlog", "w") as lf:
    p = subprocess.Popen(cmd, shell=True, stdout=lf,
                         stderr=subprocess.STDOUT, text=True)
    while True:
        try:
            rc = p.wait(timeout=30)
            break
        except subprocess.TimeoutExpired:
            hb(f"  ... gate running ({int(time.time()-t0)}s) power={power_state()}")
            if time.time() - t0 > 1800:
                p.kill()
                rc = -9
                break
secs = round(time.time() - t0, 1)
hb(f"runner rc={rc} in {secs}s; power now: {power_state()}")
try:
    tail = open(f"{WORK}/results/diag5700__baseline.runlog",
                errors="replace").read()[-1500:]
except Exception as e:
    tail = f"<no runlog: {e}>"
print(tail, flush=True)
if rc == 0 and os.path.exists(OUT):
    res = json.load(open(OUT))
    hb(f"GATE PASS ppl={res['ppl']:.4f} peak_vram={res['vram_peak_bytes']} "
       f"of {res['device_total_bytes']} gens={len(res['generations'])}")
    activity("route gate — PASSED", "done", f"baseline ppl {res['ppl']:.2f}")
else:
    hb("GATE FAIL — see runlog tail above")
    activity("route gate — FAILED", "done", "see stage report")
print("GATE_DONE rc=", rc, flush=True)
