#!/usr/bin/env python3
"""Lane 4 job04: rebuild the F16 master (deleted in campaign closing cleanup)
from the stock UD-Q4_K_M via the campaign pipeline route:
llama-quantize (build-hip-mgr) --allow-requantize -> F16, with the campaign's
cache-dropper thread against systemd-oomd. Then verify: size, tensor count,
and the refined tensor-class counts from the master itself."""
import ctypes, json, os, subprocess, threading, time
os.nice(10); os.environ.setdefault("OMP_NUM_THREADS", "8")
PH = "~/joe-link/hunt-trunk-phases.json"
def out(s=""): print(s, flush=True)
def flip(i, state, note):
    try:
        d = json.load(open(PH)); d["items"][i]["state"] = state; d["items"][i]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"FLIP FAIL {e}")
flip(2, "running", "Build v1: rebuilding F16 master from stock UD-Q4_K_M (deleted in campaign cleanup), then trunk-mix damage: trunk=f16_e4m11, hyper-connection=FP16 identity, routed experts=B8-X1 (cheapest authenticated by spill standings).")
LLAMA = "~/src/llama.cpp/build-hip-mgr/bin"
P2 = "/mnt/nvme-stage/auth-work/phase2"
SUBJ = "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf"
F16 = f"{P2}/qwen4-f16.gguf"
env = dict(os.environ); env["LD_LIBRARY_PATH"] = LLAMA + ":" + env.get("LD_LIBRARY_PATH", "")
def free_gb():
    st = os.statvfs("/mnt/nvme-stage"); return st.f_bavail * st.f_frsize / 1e9
out(f"[hb] free before: {free_gb():.0f} GB; F16 exists: {os.path.exists(F16)}")
if os.path.exists(F16) and os.path.getsize(F16) > 112e9:
    out("F16 master already present, skip rebuild")
else:
    if os.path.exists(F16): os.remove(F16)
    libc = ctypes.CDLL("libc.so.6", use_errno=True)
    _stop = threading.Event()
    def _dropper():
        fds = []
        for p in (F16,):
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
            sz = os.path.getsize(F16)/1e9 if os.path.exists(F16) else 0
            out(f"[hb] dequant running {time.time()-t0:.0f}s, F16={sz:.1f} GB, free={free_gb():.0f} GB")
    threading.Thread(target=_hb, daemon=True).start()
    t0 = time.time()
    r = subprocess.run(f"{LLAMA}/llama-quantize --allow-requantize {SUBJ} {F16} F16 8",
                       shell=True, env=env, capture_output=True, text=True, timeout=6900)
    _stop.set()
    out(f"quantize rc={r.returncode} in {time.time()-t0:.0f}s; tail: {(r.stdout+r.stderr)[-400:]}")
    if r.returncode != 0:
        flip(2, "failed", "F16 master rebuild FAILED at llama-quantize (see job hunt-trunk-04 output).")
        raise SystemExit(2)
sz = os.path.getsize(F16)
out(f"F16 master: {sz/1e9:.2f} GB, free now {free_gb():.0f} GB")
# verify tensor count + class counts from the master
import sys
sys.path.insert(0, "~/src/llama.cpp/gguf-py")
from gguf import GGUFReader
rd = GGUFReader(F16)
names = [t.name for t in rd.tensors]
out(f"TENSORS: {len(names)}")
import collections
def classify(n, nd):
    if ".hc_" in n or n.startswith("output_hc_") or ".nextn.hc_head_" in n: return "hyperconnection"
    if nd == 3: return "routed_experts_3d"
    if "_shexp" in n: return "shared_expert"
    if n.endswith("ffn_gate_inp.weight"): return "router"
    if ".ssm_" in n or ".attn_qkv_gate." in n: return "deltanet"
    if ".attn_" in n or ".indexer." in n: return "attention"
    return "other_dense"
cls = collections.Counter()
for t in rd.tensors:
    cls[classify(t.name, len(t.shape))] += 1
out("CLASS COUNTS (F16 master): " + json.dumps(dict(cls)))
out("JOB04 DONE")
