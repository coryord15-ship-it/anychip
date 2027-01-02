#!/usr/bin/env python3
"""Probe source inspection: how does gemm_probe.cpp write C files per
mode, and do the binary/source mtimes explain a behavior change?
Read-only diagnostic; does NOT touch activity.json."""
import os, subprocess, time

OUT = "~/discovery-9070xt"
for f in ("gemm_probe.cpp", "probe1201", "probe1010"):
    p = os.path.join(OUT, f)
    try:
        st = os.stat(p)
        print(f"{f}: {st.st_size} B, mtime {time.strftime('%H:%M:%S', time.localtime(st.st_mtime))}", flush=True)
    except Exception as e:
        print(f"{f}: {e}", flush=True)
r = subprocess.run(f"grep -n 'fwrite\\|ofstream\\|write_c\\|--c\\|cpath\\|out_c' {OUT}/gemm_probe.cpp | head -40",
                   shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
r = subprocess.run(f"grep -n 'mode ==' {OUT}/gemm_probe.cpp | head -30", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("INSPECT DONE", flush=True)
