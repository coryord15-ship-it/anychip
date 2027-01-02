#!/usr/bin/env python3
"""CPU session recon: BLAS config, torch availability, ISA flags, threads."""
import json, os, subprocess, sys, time
try:
    import numpy as np
except ImportError:
    if os.environ.get("DISCOVERY_REEXEC") != "1":
        os.environ["DISCOVERY_REEXEC"] = "1"
        os.execv("/usr/bin/python3", ["/usr/bin/python3", os.path.abspath(__file__)])
    raise

def hb(msg):
    print(f"[hb {time.strftime('%H:%M:%S')}] {msg}", flush=True)

ACT = "~/joe-link/activity.json"
def activity(state, progress=None):
    d = {"device": "9900X3D (cpu)", "working_on": "CPU session recon",
         "started": time.strftime("%I:%M %p"), "state": state}
    if progress: d["progress"] = progress
    try:
        with open(ACT, "w") as f: json.dump(d, f)
    except Exception as e:
        hb(f"activity write failed: {e}")

activity("running", progress="step 1 of 1 - recon")
try:
    hb(f"numpy {np.__version__}")
    try:
        np.show_config()
    except Exception as e:
        hb(f"show_config failed: {e}")
    flags = ""
    for line in open("/proc/cpuinfo"):
        if line.startswith("flags"):
            flags = line; break
    want = ["avx512f", "avx512_bf16", "avx512_vnni", "avx512_fp16", "avx512bw", "avx512vl",
            "avx512_vpopcntdq", "avx512vbmi", "fma", "avx2"]
    have = [w for w in want if w in flags.split()]
    hb(f"ISA flags present: {have}")
    hb(f"cpu count: {os.cpu_count()}")
    try:
        import torch
        hb(f"torch {torch.__version__} threads={torch.get_num_threads()} mkldnn={torch.backends.mkldnn.is_available()}")
        hb(f"torch cpu device ok: {torch.zeros(2).sum().item()}")
    except Exception as e:
        hb(f"torch UNAVAILABLE: {type(e).__name__}: {e}")
    try:
        import scipy
        hb(f"scipy {scipy.__version__}")
    except Exception as e:
        hb(f"scipy UNAVAILABLE: {type(e).__name__}: {e}")
    r = subprocess.run("ls /opt 2>/dev/null; ls ~/aocl* ~/AOCL* 2>/dev/null; ldconfig -p 2>/dev/null | grep -iE 'blis|aocl|openblas|mkl' | head -8",
                       shell=True, capture_output=True, text=True)
    hb("libs: " + " | ".join(r.stdout.strip().splitlines()))
    hb("RECON DONE")
finally:
    activity("done", progress="step 1 of 1 - recon")
