#!/usr/bin/env python3
"""Hunt for TensileLibrary.dat / gfx1030 tensile files on the box.
Read-only; does NOT touch activity.json."""
import subprocess

r = subprocess.run("find ~ -name 'TensileLibrary.dat' 2>/dev/null; "
                   "find ~ -name '*gfx1030*' 2>/dev/null | head -20; "
                   "ls ~/rocblas-gfx1036-build/library 2>/dev/null | head; "
                   "find ~/rocblas-gfx1036-build -maxdepth 3 -name 'TensileLibrary*' 2>/dev/null | head -8",
                   shell=True, capture_output=True, text=True)
print(r.stdout, flush=True)
print("HUNT DONE", flush=True)
