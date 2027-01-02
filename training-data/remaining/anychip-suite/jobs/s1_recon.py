import json, os, subprocess, sys, time

OUT = os.path.expanduser("~/battery-out")
os.makedirs(OUT, exist_ok=True)
res = {}

def sh(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"

def beat(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)

beat("recon start")
res["whoami"] = sh("whoami; hostname; date -Is")
res["uname"] = sh("uname -a")
res["rocm_version"] = sh("cat /opt/rocm/.info/version 2>/dev/null; ls -d /opt/rocm-* 2>/dev/null; which rocm-smi; rocm-smi --version 2>/dev/null | head -3")
beat("rocm version done")

res["gpu_list"] = sh("rocm-smi --listid 2>/dev/null; rocm-smi --showid 2>/dev/null | head -20")
res["clocks"] = sh("rocm-smi --showclocks 2>/dev/null | head -40")
res["power_temp"] = sh("rocm-smi --showpower --showtemp --showuse 2>/dev/null | head -30")
res["perflevel"] = sh("rocm-smi --showperflevel 2>/dev/null | head -10")
res["sudo_noninteractive"] = sh("sudo -n true 2>&1; echo rc=$?")
beat("smi recon done")

# C6 item 1917: rocprofv3 presence
res["rocprofv3"] = sh("which rocprofv3 rocprof 2>/dev/null; ls /opt/rocm/bin/ 2>/dev/null | grep -i rocprof; python3 -c 'import rocprofiler_sdk' 2>&1 | head -2; ls /opt/rocm/lib/rocprofiler-sdk 2>/dev/null | head")
beat("rocprofv3 check done (#1917)")

# processes: Q-tip must be down; GPU must be idle
res["gpu_procs"] = sh("ps aux | grep -iE 'llama|lmstudio|qtip' | grep -v grep | head; rocm-smi --showpids 2>/dev/null | head -15")
res["venvs"] = sh("ls -d ~/torch211-venv ~/why-phase ~/*venv* 2>/dev/null; ls ~/why-phase/ 2>/dev/null | head -20")
beat("proc/venv recon done")

# torch recon + timer resolution in the campaign venv
torch_probe = r'''
import json, time, statistics
import torch
out = {}
out["torch"] = torch.__version__
out["hip"] = torch.version.hip
out["ndev"] = torch.cuda.device_count()
out["names"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
torch.cuda.set_device(0)
# host timer resolution
deltas = []
prev = time.perf_counter_ns()
for _ in range(2000):
    now = time.perf_counter_ns()
    if now > prev:
        deltas.append(now - prev)
    prev = now
out["host_timer_min_ns"] = min(deltas) if deltas else None
out["host_timer_median_ns"] = statistics.median(deltas) if deltas else None
# cuda event timer resolution: empty event pairs
a = torch.empty(1, device="cuda")
torch.cuda.synchronize()
ev_deltas = []
for _ in range(300):
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record(); e.record(); torch.cuda.synchronize()
    d = s.elapsed_time(e)
    if d > 0:
        ev_deltas.append(d)
out["event_min_positive_ms"] = min(ev_deltas) if ev_deltas else None
out["event_zero_frac"] = 1.0 - len(ev_deltas)/300.0
# small kernel timing quantum: time a tiny kernel N times, look at delta histogram granularity
x = torch.randn(1024, device="cuda")
vals = []
for _ in range(200):
    s = torch.cuda.Event(enable_timing=True); e = torch.cuda.Event(enable_timing=True)
    s.record(); y = x + 1.0; e.record(); torch.cuda.synchronize()
    vals.append(round(s.elapsed_time(e), 4))
uniq = sorted(set(vals))
out["tiny_kernel_time_values_ms"] = uniq[:12]
gaps = [round(uniq[i+1]-uniq[i], 4) for i in range(min(len(uniq)-1, 11))]
out["tiny_kernel_time_gaps_ms"] = gaps
print(json.dumps(out))
'''
r = subprocess.run([os.path.expanduser("~/torch211-venv/bin/python"), "-c", torch_probe],
                   capture_output=True, text=True, timeout=600)
res["torch_probe_raw"] = (r.stdout + r.stderr).strip()[-3000:]
beat("torch probe done")

with open(os.path.join(OUT, "s1_recon.json"), "w") as f:
    json.dump(res, f, indent=1)
print(json.dumps(res, indent=1)[:6000], flush=True)
beat("recon complete")
