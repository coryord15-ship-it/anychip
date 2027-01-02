#!/usr/bin/env python3
"""Battery session 5 — #1701 part 1: cooperative-matrix probe."""
import base64, json, os, subprocess, time
OUT = os.path.expanduser("~/battery-out")
W = "/tmp/coop5"; os.makedirs(W, exist_ok=True)
res = {"boundary": {"stack": "RADV Vulkan 1.4.318", "date": time.strftime("%Y-%m-%d %H:%M %Z")}}
def run(cmd, env=None, timeout=120):
    e = dict(os.environ)
    if env: e.update(env)
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True,
                           timeout=timeout, env=e, cwd=W)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -9, "TIMEOUT"
with open(os.path.join(W, "coopmat_probe.c"), "wb") as f:
    f.write(base64.b64decode("TRAINING_PAYLOAD payloads/c9609d5735fc87e5.b64.txt"))
rc, out = run("gcc -O2 -o coopmat_probe coopmat_probe.c -lvulkan > build.log 2>&1; echo rc=$?; tail -4 build.log")
res['build'] = out[-200:]
print(out.strip()[-150:], flush=True)
for dev in ("9070", "5700"):
    rc, out = run("./coopmat_probe", env={"DEVNAME": dev})
    res[f'coopmat_{dev}'] = out[-3500:]
    print(f"--- {dev} rc={rc} ---\n{out[-1200:]}", flush=True)
with open(os.path.join(OUT, 's5_coopmat.json'), 'w') as f:
    json.dump(res, f, indent=1)
print("coopmat complete", flush=True)
