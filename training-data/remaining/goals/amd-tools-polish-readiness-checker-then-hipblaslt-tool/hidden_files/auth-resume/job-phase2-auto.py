#!/usr/bin/env python3
"""AUTO run (Cory's amendment, Dec 13 12:30 AM): blk_int8el_b16's
Q8_0, memory loading on AUTO — no -ngl / --n-cpu-moe / split flags.
(1) llama-fit-params records the stack's own placement decision;
(2) llama-bench with pure defaults; (3) llama-bench -ngl auto if
accepted. TN orientation: llama.cpp's GGUF path exposes no NN/TN
switch — recorded as not-applicable in the drop."""
import json, os, re, subprocess, time

os.nice(10)
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
MODEL = "/mnt/nvme-stage/auth-work/phase2/qwen4-q8_0-blk_int8el_b16.gguf"
OUT = "/mnt/nvme-stage/auth-work/phase2/results/AUTO__blk_int8el_b16.json"
ACT = "~/joe-link/activity.json"
env = dict(os.environ)
env["HIP_VISIBLE_DEVICES"] = "0"
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def act(progress):
    try:
        with open(ACT, "w") as f:
            json.dump({"device": "9070 XT (gfx1201)",
                       "working_on": "spillover AUTO",
                       "started": time.strftime("%I:%M %p"),
                       "state": "running", "progress": progress,
                       "steps": [{"name": "AUTO speed run",
                                  "fraction": 0.5}]}, f)
    except Exception:
        pass

def run(tag, cmd, timeout=3600):
    act(f"AUTO — {tag}")
    hb(f"AUTO {tag}: {cmd[:120]}")
    t0 = time.time()
    p = subprocess.Popen(cmd, shell=True, env=env,
                         stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True,
                         start_new_session=True)
    out = []
    import threading
    def rd():
        for line in p.stdout:
            out.append(line)
    threading.Thread(target=rd, daemon=True).start()
    last = time.time()
    while p.poll() is None:
        if time.time() - last > 60:
            last = time.time()
            hb(f"  ... AUTO {tag} running ({int(time.time()-t0)}s)")
        if time.time() - t0 > timeout:
            os.killpg(os.getpgid(p.pid), 9)
            return -9, "".join(out), time.time() - t0
        time.sleep(2)
    return p.wait(), "".join(out), time.time() - t0

rec = {"config": "AUTO", "candidate": "blk_int8el_b16", "runs": {}}
rc, out, dt = run("fit-params",
                  f"{LLAMA}/llama-fit-params -m {MODEL} -c 512 2>&1 | "
                  "tail -30")
rec["runs"]["fit_params"] = {"rc": rc, "seconds": dt,
                             "tail": out[-1500:]}
hb(f"fit-params rc={rc}")
rc, out, dt = run("bench-defaults", f"{LLAMA}/llama-bench -m {MODEL}")
pp = re.search(r"pp512\s*\|\s*([\d.]+)", out)
tg = re.search(r"tg128\s*\|\s*([\d.]+)", out)
rec["runs"]["bench_defaults"] = {
    "rc": rc, "seconds": dt,
    "pp512": float(pp.group(1)) if pp else None,
    "tg128": float(tg.group(1)) if tg else None,
    "tail": out[-800:]}
hb(f"bench defaults rc={rc} pp={rec['runs']['bench_defaults']['pp512']}"
   f" tg={rec['runs']['bench_defaults']['tg128']}")
rc, out, dt = run("bench-ngl-auto",
                  f"{LLAMA}/llama-bench -m {MODEL} -ngl auto")
pp = re.search(r"pp512\s*\|\s*([\d.]+)", out)
tg = re.search(r"tg128\s*\|\s*([\d.]+)", out)
rec["runs"]["bench_ngl_auto"] = {
    "rc": rc, "seconds": dt,
    "pp512": float(pp.group(1)) if pp else None,
    "tg128": float(tg.group(1)) if tg else None,
    "tail": out[-800:]}
hb(f"bench -ngl auto rc={rc} "
   f"pp={rec['runs']['bench_ngl_auto']['pp512']} "
   f"tg={rec['runs']['bench_ngl_auto']['tg128']}")
json.dump(rec, open(OUT, "w"), indent=1)
hb("AUTO RUN COMPLETE")
print("=== done ===")
