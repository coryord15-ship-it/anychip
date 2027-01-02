import glob, json, os, re, subprocess, sys, threading, time

OUT = os.path.expanduser("~/battery-out")
res = {"boundary": {"device": "RX 9070 XT gfx1201", "rocm": "7.2.4",
                    "date": time.strftime("%Y-%m-%d %H:%M %Z"),
                    "purpose": "A/B: original WHY binaries vs battery verify rig, "
                               "same job, continuous sysfs clock log"}}

def beat(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def pin(level):
    try:
        r = subprocess.run(["sudo", "-n", "rocm-smi", f"--setperflevel={level}"],
                           capture_output=True, text=True, timeout=30)
        return (r.stdout + r.stderr).strip()[:100]
    except Exception as e:
        return f"ERR {e}"

# continuous clock log via sysfs (fast reads)
clock_log = []
stop_flag = {"stop": False}
def clock_thread():
    paths = glob.glob("/sys/class/drm/card*/device/hwmon/hwmon*/freq1_input")
    while not stop_flag["stop"]:
        vals = []
        for p in paths:
            try:
                with open(p) as f:
                    vals.append(int(f.read().strip()) // 1000000)
            except Exception:
                pass
        clock_log.append({"t": round(time.time(), 2), "mhz": vals})
        time.sleep(0.1)

def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.stdout + r.stderr

beat("locating original WHY binaries")
listing = run("ls -la ~/why-phase/swmma/ ~/why-phase/int4/ 2>/dev/null | grep -vE '\\.cpp|\\.log|\\.s$|temps' | head -40")
res["binary_listing"] = listing
print(listing[:1200], flush=True)

res["pin"] = pin("high")
time.sleep(2)
th = threading.Thread(target=clock_thread, daemon=True)
th.start()

segments = {}
def segment(name, cmd):
    t0 = time.time()
    out = run(cmd)
    segments[name] = {"wall_s": round(time.time() - t0, 1), "output": out.strip()[:1500]}
    beat(f"segment {name} done ({segments[name]['wall_s']}s)")
    print(out.strip()[:900], flush=True)

segment("orig_swmma_main", "~/why-phase/swmma/swmma_main 2>&1 | grep -E 'throughput|Gops|TOPS|t_f16s|t_iu8s|t_iu4s|t_fp8s'")
segment("orig_dense_f16x16", "~/why-phase/swmma/dense_f16x16 2>&1 | grep -E 'dense f16'")
seg = run("ls ~/why-phase/int4/")
cands = [ln.split()[-1] for ln in seg.splitlines() if ln and not ln.endswith(('.cpp', '.log', '.txt', '.s'))]
int4_exe = None
for c in cands:
    p = os.path.expanduser(f"~/why-phase/int4/{c}")
    if os.path.isfile(p) and os.access(p, os.X_OK) and "int4" in c:
        int4_exe = p
        break
res["int4_exe_found"] = int4_exe
if int4_exe:
    segment("orig_int4_main", f"{int4_exe} 2>&1 | grep -E 'TOPS|throughput'")
segment("battery_verify_rig", "~/battery-out/verify/verify_rig 2>&1 | grep -E 'ARM (D_IU8|D_IU4|D_F16_F32ACC|S_IU8|S_IU4_64|S_FP8_FP8) blocks=960 ilp=1|DONE'")

stop_flag["stop"] = True
th.join(timeout=2)
res["segments"] = segments
mhz = [v for e in clock_log for v in e["mhz"]]
res["clock_log_n"] = len(clock_log)
if mhz:
    res["sclk_mhz_min"] = min(mhz)
    res["sclk_mhz_max"] = max(mhz)
    res["sclk_mhz_median"] = sorted(mhz)[len(mhz) // 2]
res["unpin"] = pin("auto")
with open(os.path.join(OUT, "s1_verify_ab.json"), "w") as f:
    json.dump(res, f, indent=1)
beat("A/B complete")
