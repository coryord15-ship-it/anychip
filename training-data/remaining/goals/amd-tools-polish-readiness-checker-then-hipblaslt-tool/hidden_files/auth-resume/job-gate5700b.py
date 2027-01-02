#!/usr/bin/env python3
"""Gate retry: patch runner.py's FSDP stub to also set the attribute on
the parent torch.distributed module (sys.modules alone does not make
`torch.distributed.fsdp` resolvable as an attribute — transformers'
integrations/fsdp.py accesses it that way), then rerun the baseline
gate on the 5700 route."""
import json, os, subprocess, time

WORK = "/mnt/nvme-stage/auth-work"
ACT = "~/joe-link/activity.json"
LABEL = "5700 XT (gfx1010)"
PY = "~/venv-torch-build/bin/python"
PP = f"{WORK}/libs1010b:~/src/pytorch"
ENV = ("HIP_VISIBLE_DEVICES=1 "
       "LD_LIBRARY_PATH=~/rocblas-gfx1010-install/lib")
OUT = f"{WORK}/results/diag5700__baseline.json"
RUNNER = f"{WORK}/runner.py"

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

activity("route gate — baseline sanity (retry)", "running", "patching runner")
src = open(RUNNER).read()
anchor = '        sys.modules["torch.distributed.fsdp"] = _fake\n'
if "torch.distributed as _dist" in src:
    hb("patch already present")
elif anchor in src:
    src = src.replace(anchor, anchor +
        "        import torch.distributed as _dist\n"
        "        _dist.fsdp = _fake\n", 1)
    open(RUNNER, "w").write(src)
    hb("runner patched: parent attribute set added")
else:
    hb("ABORT: patch anchor not found verbatim")
    activity("route gate — ABORTED (patch anchor)", "done", "aborted")
    raise SystemExit(2)
rc, out = sh(f"{PY} -m py_compile {RUNNER} && echo COMPILE-OK")
hb(f"py_compile: {out} rc={rc}")
if rc != 0:
    raise SystemExit(2)

ps = power_state()
hb(f"power: {ps}")
if ps.get("gpu_control") != "on":
    for fn in ("0000:07:00.0", "0000:07:00.1"):
        sh(f"echo on | sudo -n tee /sys/bus/pci/devices/{fn}/power/control")
    hb(f"power re-applied: {power_state()}")

activity("route gate — baseline sanity (retry)", "running", "baseline run")
cmd = (f"{ENV} PYTHONPATH={PP} {PY} {RUNNER} "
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
