#!/usr/bin/env python3
"""Cory's live test: Qwen4 generating a long string on the
9070 (champion, already up), first alone, then while the
manager runs its dispatch loop on the iGPU. Same prompt,
same length, server-reported tok/s both times. Also counts
manager iterations and samples iGPU memory during the load
so the manager's presence is proven, not assumed."""
import subprocess, time, os, json, urllib.request

WORK = "~/joe-link/gap-probe"
MGR = os.path.join(WORK, "manager_v0")
PROMPT = ("Write an extremely long, detailed technical explanation of how a "
          "diesel engine works, section by section, going into as much "
          "detail as you can on every component and every stroke of the cycle.")

def run(cmd, timeout=120, extra_env=None):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    if extra_env:
        env.update(extra_env)
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

def gpu_used(idx):
    rc, out = run(f"rocm-smi --showmeminfo vram 2>/dev/null | sed -n 's/.*GPU\\[{idx}\\].*Used Memory.*: \\([0-9]*\\).*/\\1/p' | head -1", 30)
    try:
        return int(out)
    except Exception:
        return -1

def generate(label):
    body = json.dumps({"prompt": PROMPT, "n_predict": 1500, "temperature": 0.0,
                       "ignore_eos": True, "cache_prompt": False}).encode()
    req = urllib.request.Request("http://127.0.0.1:8080/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        data = json.load(r)
    wall = time.time() - t0
    t = data.get("timings", {})
    print(f"{label}: predicted_per_second={t.get('predicted_per_second')} "
          f"prompt_per_second={t.get('prompt_per_second')} "
          f"predicted_n={t.get('predicted_n')} wall={wall:.1f}s", flush=True)
    return t.get("predicted_per_second")

print("QTIP_HEALTH: " + run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1], flush=True)
base = generate("GEN_BASELINE_ALONE")
# Start the manager loop, sustained.
logf = os.path.join(WORK, "manager-loop.log")
run(f"rm -f {logf}", 15)
env = dict(os.environ)
env.update({"HIP_VISIBLE_DEVICES": "2", "HSA_OVERRIDE_GFX_VERSION": "10.3.0"})
loop = subprocess.Popen(
    f"while true; do {MGR} >> {logf} 2>&1; done",
    shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env,
    preexec_fn=os.setsid)
time.sleep(6)
print(f"MANAGER_RUNNING: igpu_used={gpu_used(2)}", flush=True)
loaded = generate("GEN_WITH_MANAGER")
print(f"DURING: igpu_used={gpu_used(2)}", flush=True)
run(f"pkill -9 -f manager_v0; sleep 1", 30)
iters = run(f"grep -c MANAGER_V0_DONE {logf}", 30)[1]
print(f"MANAGER_ITERATIONS_DURING_TEST: {iters}", flush=True)
print("QTIP_HEALTH_AFTER: " + run("curl -s --max-time 5 http://127.0.0.1:8080/health", 30)[1], flush=True)
print(f"RESULT: baseline={base} with_manager={loaded}", flush=True)
print("DONE_LIVE_TEST", flush=True)
