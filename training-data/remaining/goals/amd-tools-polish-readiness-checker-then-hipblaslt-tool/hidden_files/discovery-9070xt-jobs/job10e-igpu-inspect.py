#!/usr/bin/env python3
"""Inspect the rocblas-gfx1036 install's library dir + sibling installs.
Read-only; does NOT touch activity.json."""
import os, subprocess

def ls(p):
    try:
        items = sorted(os.listdir(p))
        print(f"{p}: {len(items)} entries", flush=True)
        for it in items[:60]:
            print("  " + it, flush=True)
    except Exception as e:
        print(f"{p}: {e}", flush=True)

ls("~/rocblas-gfx1036-install/lib/rocblas/library")
ls("~/rocblas-gfx1036-install/lib")
r = subprocess.run("ls -d ~/*rocblas* ~/*combo* 2>/dev/null", shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
r = subprocess.run("find ~/rocblas-gfx1036-install -name 'TensileLibrary*' 2>/dev/null | head; "
                   "find ~ -maxdepth 3 -name 'TensileLibrary.dat' 2>/dev/null | head",
                   shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("INSPECT DONE", flush=True)
