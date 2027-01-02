import glob, json, os, re, subprocess, sys, threading, time
VENV_PY = os.path.expanduser("~/torch211-venv/bin/python")
if "torch211-venv" not in sys.executable and os.path.exists(VENV_PY):
    os.execv(VENV_PY, [VENV_PY, os.path.abspath(__file__)] + sys.argv[1:])

OUT = os.path.expanduser("~/battery-out")
res = {"boundary": {"device": "RX 9070 XT gfx1201", "rocm": "7.2.4",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z"),
                    "purpose": "second clock point: same rigs after a sustained-"
                               "load DPM ramp, sysfs sclk logged at 100 ms"}}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def pin(level):
    try:
        r = subprocess.run(["sudo", "-n", "rocm-smi", f"--setperflevel={level}"],
                           capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()[:100]
    except Exception as e:
        return f"ERR {e}"

# find the 9070 XT hwmon freq path: pick the card whose name file says 9070
def find_sclk_path():
    for name_p in glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/name"):
        try:
            with open(name_p) as f:
                nm = f.read().strip()
        except Exception:
            continue
        freq = os.path.join(os.path.dirname(name_p), "freq1_input")
        if os.path.exists(freq):
            return freq, nm
    return None, None

sclk_path, hwmon_name = find_sclk_path()
res["sclk_path"] = sclk_path
res["hwmon_name"] = hwmon_name
beat(f"sclk path: {sclk_path} ({hwmon_name})")

samples = []
stop_flag = {"stop": False}
def sampler():
    while not stop_flag["stop"]:
        try:
            with open(sclk_path) as f:
                samples.append(int(f.read().strip()) // 1000000)
        except Exception:
            pass
        time.sleep(0.1)

def stats(vals):
    if not vals:
        return None
    s = sorted(vals)
    return {"n": len(s), "min": s[0], "p10": s[len(s) // 10],
            "median": s[len(s) // 2], "p90": s[9 * len(s) // 10], "max": s[-1]}

res["pin"] = pin("high")
time.sleep(1)
th = threading.Thread(target=sampler, daemon=True)
th.start()

beat("burn-in: 15 s sustained BF16 GEMM to ramp DPM")
import torch
torch.cuda.set_device(0)
a = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
b = torch.randn(8192, 8192, device="cuda", dtype=torch.bfloat16)
t0 = time.time()
while time.time() - t0 < 15:
    a = a @ b
torch.cuda.synchronize()
del a, b
torch.cuda.empty_cache()
res["sclk_during_burn"] = stats(samples)
beat(f"burn done; sclk during burn: {res['sclk_during_burn']}")

mark = len(samples)
def run_rig(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=900)
    return r.stdout + r.stderr

out1 = run_rig("~/why-phase/swmma/swmma_main 2>&1 | grep -E 't_f16s|t_iu8s|t_iu4s|t_fp8s'")
res["orig_swmma_after_burn"] = out1.strip()[:800]
print(out1.strip()[:800], flush=True)
out2 = run_rig("~/why-phase/int4/int4_v1 2>&1 | grep -E 'TOPS'")
res["orig_int4_after_burn"] = out2.strip()[:400]
print(out2.strip()[:400], flush=True)
out3 = run_rig("~/battery-out/verify/verify_rig 2>&1 | grep -E 'ARM (D_IU8|D_IU4|S_IU8|S_FP8_FP8|D_F16_F32ACC) '")
res["verify_rig_after_burn"] = out3.strip()[:1500]
print(out3.strip()[:1200], flush=True)
res["sclk_during_rigs"] = stats(samples[mark:])
beat(f"sclk during rigs: {res['sclk_during_rigs']}")

stop_flag["stop"] = True
th.join(timeout=2)
res["unpin"] = pin("auto")
with open(os.path.join(OUT, "s1_verify_clock.json"), "w") as f:
    json.dump(res, f, indent=1)
beat("clock-point job complete")
