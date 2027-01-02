#!/usr/bin/env python3
"""Inspect merged/combo rocBLAS installs' library layouts.
Read-only; does NOT touch activity.json."""
import os, subprocess

for base in ("~/rocblas-merged-library", "~/rocblas-combo-install"):
    print(f"== {base}", flush=True)
    r = subprocess.run(f"find {base} -maxdepth 4 -name 'TensileLibrary*' 2>/dev/null | head -25; "
                       f"ls {base} 2>/dev/null; ls {base}/lib/rocblas/library 2>/dev/null | head",
                       shell=True, capture_output=True, text=True)
    print(r.stdout, flush=True)
print("INSPECT2 DONE", flush=True)
