#!/usr/bin/env python3
"""Lane 4 job05e: quantize-only retry #2 for trunkmix.
Spot-checks already passed in job05c (trunk exact e4m11, expert slice
exact B8-X1, hc identical, clean identical). Job05c's quantize was
oomd-killed at 04:48:35 (Q8 partial 17.36 GB) despite the dropper -
page cache held both 112 GB F16 files when the quantize stream started.
This retry flushes caches first (sudo drop_caches, convenience-mode
passwordless sudo) + fadvise-DONTNEED on the master, then quantizes
with the campaign cache-dropper thread."""
import ctypes, json, os, subprocess, threading, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS", "8")
PH = "~/joe-link/hunt-trunk-phases.json"
def out(s=""): print(s, flush=True)
def flip(i, state, note):
    try:
        d = json.load(open(PH)); d["items"][i]["state"] = state; d["items"][i]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"FLIP FAIL {e}")
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
P2 = "/mnt/nvme-stage/auth-work/phase2"
F16 = f"{P2}/qwen4-f16.gguf"
DMG = f"{P2}/qwen4-f16-trunkmix.gguf"
Q8 = f"{P2}/qwen4-q8_0-trunkmix.gguf"
DONE = f"{P2}/qwen4-q8_0-trunkmix.DONE"
ENV = dict(os.environ); ENV["LD_LIBRARY_PATH"] = LLAMA + ":" + ENV.get("LD_LIBRARY_PATH", "")
assert os.path.getsize(DMG) == 112810987616, "DMG size wrong"
if os.path.exists(Q8): os.remove(Q8)
r = subprocess.run("echo 3 | sudo -n tee /proc/sys/vm/drop_caches", shell=True, capture_output=True, text=True, timeout=120)
out(f"drop_caches rc={r.returncode} out={r.stdout.strip()!r} err={r.stderr.strip()[:200]!r}")
libc = ctypes.CDLL("libc.so.6", use_errno=True)
try:
    fd = os.open(F16, os.O_RDONLY); libc.posix_fadvise(fd, 0, 0, 4); os.close(fd)
    out("fadvise DONTNEED on master done")
except Exception as e:
    out(f"fadvise master failed: {e}")
out("free RAM now: " + subprocess.run("free -g | head -2 | tail -1", shell=True, capture_output=True, text=True).stdout.strip())
_stop = threading.Event()
def _dropper():
    fds = []
    for p in (DMG, Q8):
        try: fds.append(os.open(p, os.O_RDONLY))
        except Exception: pass
    while not _stop.is_set():
        for fd in fds:
            try: libc.posix_fadvise(fd, 0, 0, 4)
            except Exception: pass
        time.sleep(8)
    for fd in fds: os.close(fd)
threading.Thread(target=_dropper, daemon=True).start()
def _hb():
    t0 = time.time()
    while not _stop.is_set():
        time.sleep(60)
        sz = os.path.getsize(Q8)/1e9 if os.path.exists(Q8) else 0
        out(f"[hb] quantize running {time.time()-t0:.0f}s, Q8={sz:.1f} GB")
threading.Thread(target=_hb, daemon=True).start()
t0 = time.time()
p = subprocess.run(f"{LLAMA}/llama-quantize --allow-requantize {DMG} {Q8} Q8_0 8",
                   shell=True, env=ENV, capture_output=True, text=True, timeout=3000)
_stop.set()
out(f"quantize rc={p.returncode} in {time.time()-t0:.0f}s; tail: {(p.stdout+p.stderr)[-300:]}")
if p.returncode != 0:
    flip(2, "failed", "trunkmix quantize retry #2 FAILED at llama-quantize (damaged F16 survives).")
    raise SystemExit(2)
os.remove(DMG)
open(DONE, "w").write("trunkmix\n")
st = os.statvfs("/mnt/nvme-stage")
out(f"trunkmix Q8_0 done: {os.path.getsize(Q8)/1e9:.2f} GB; NVMe free {st.f_bavail*st.f_frsize/1e9:.0f} GB")
flip(2, "done", "Mixed file v1 BUILT: trunk (355 dense 2D) f16_e4m11, hyper-connection mixers FP16 identity (168 2D hc tensors excluded), routed experts (123 3D) B8-X1; damage 478/478 in 4,159 s; spot-checks exact (pread method); Q8_0 built on quantize retry #2 after two systemd-oomd unit kills (04:43 self-check, 04:48 quantize #1) - cache flush + dropper on the successful run. Constraint: article's 4-bit expert arm unavailable - all 4-bit-class formats failed authentication and are banned by Cory's order; cheap arm = cheapest authenticated (~8.5-bit class).")
out("JOB05E DONE")
