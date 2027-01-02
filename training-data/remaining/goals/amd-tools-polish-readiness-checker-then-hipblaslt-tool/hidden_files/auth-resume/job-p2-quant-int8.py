#!/usr/bin/env python3
"""Quantize-only recovery for blk_int8el_b16: the damaged F16 survived the
oomd kill (the cand job deletes it only after quantize succeeds).
Deletes the partial Q8, re-runs llama-quantize with a cache-dropper
thread (posix_fadvise DONTNEED over both files every 8 s — the
quantize's own 112 GB mmap stream is what tripped systemd-oomd at
67.74% pressure), then writes the DONE marker and removes the DMG.
"""
import ctypes, os, subprocess, threading, time

os.nice(10)
CAND = "blk_int8el_b16"
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
P2 = "/mnt/nvme-stage/auth-work/phase2"
DMG = f"{P2}/qwen4-f16-{CAND}.gguf"
Q8 = f"{P2}/qwen4-q8_0-{CAND}.gguf"
DONE = f"{P2}/qwen4-q8_0-{CAND}.DONE"
ACT = "~/joe-link/activity.json"

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

def act(progress, state="running"):
    try:
        import json
        with open(ACT, "w") as f:
            json.dump({"device": "9900X3D CPU",
                       "working_on": f"convert — {CAND}",
                       "started": time.strftime("%I:%M %p"),
                       "state": state, "progress": progress,
                       "steps": [{"name": "requantize Q8_0",
                                  "fraction": 0.5}]}, f)
    except Exception:
        pass

assert os.path.exists(DMG), "damaged F16 missing!"
if os.path.exists(Q8):
    os.remove(Q8)
    hb("removed partial Q8 from the oomd-killed run")
act(f"requantize — {CAND}: llama-quantize with cache dropper")

libc = ctypes.CDLL("libc.so.6", use_errno=True)
stop = threading.Event()

def dropper():
    fds = []
    for path, mode in ((DMG, os.O_RDONLY), (Q8, os.O_RDONLY)):
        try:
            fds.append(os.open(path, mode))
        except Exception:
            pass
    while not stop.is_set():
        for fd in fds:
            try:
                libc.posix_fadvise(fd, 0, 0, 4)  # DONTNEED, whole file
            except Exception:
                pass
        time.sleep(8)
    for fd in fds:
        os.close(fd)

threading.Thread(target=dropper, daemon=True).start()
env = dict(os.environ)
env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")
t0 = time.time()
p = subprocess.Popen(f"{LLAMA}/llama-quantize --allow-requantize "
                     f"{DMG} {Q8} Q8_0 8", shell=True, env=env,
                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True)
last = time.time()
for line in p.stdout:
    if time.time() - last > 60:
        last = time.time()
        sz = os.path.getsize(Q8) / 1e9 if os.path.exists(Q8) else 0
        hb(f"quantize running ({(time.time()-t0)/60:.1f} min), "
           f"Q8={sz:.1f} GB")
rc = p.wait()
stop.set()
hb(f"quantize rc={rc} in {(time.time()-t0)/60:.1f} min")
if rc != 0:
    raise SystemExit(2)
sz = os.path.getsize(Q8)
hb(f"Q8 size: {sz/1e9:.2f} GB")
assert sz > 55e9, "Q8 suspiciously small"
os.remove(DMG)
open(DONE, "w").write(CAND + "\n")
act(f"convert — {CAND}: Q8_0 built ({sz/1e9:.2f} GB)", state="done")
hb(f"{CAND}: QUANTIZE RECOVERY COMPLETE")
print("=== done ===")
