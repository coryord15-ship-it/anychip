#!/usr/bin/env python3
"""Job11 diagnostic: why did hgrid fail and igrid lose its C file on
gfx1201? Runs single probe calls with full output printed.
Bookkeeping/diagnostic step: does NOT touch activity.json."""
import os, subprocess

def hb(msg):
    print(msg, flush=True)

OUT = "~/discovery-9070xt"
EMU = OUT + "/emuisa1201"
PROBE = OUT + "/probe1201"
ENV = "LD_LIBRARY_PATH=/opt/rocm/lib "

def run(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r

r = run(ENV + PROBE + " --arch gfx1201 --list")
hb("LIST: " + (r.stdout + r.stderr)[:600])
for label, args in (
    ("hgrid fp32", f"--mode hgrid --dtype fp32 --a {EMU}/A32.bin --b {EMU}/B32.bin --c {EMU}/D32.bin --reps 3"),
    ("igrid", f"--mode igrid --a {EMU}/A8i.bin --b {EMU}/B8i.bin --c {EMU}/D8i.bin --sa 0.001 --sb 0.001 --reps 3"),
):
    if os.path.exists(f"{EMU}/D32.bin"): os.remove(f"{EMU}/D32.bin")
    if os.path.exists(f"{EMU}/D8i.bin"): os.remove(f"{EMU}/D8i.bin")
    r = run(ENV + PROBE + " --arch gfx1201 " + args)
    hb(f"== {label}: rc={r.returncode}")
    hb((r.stdout + r.stderr)[:1200])
    hb(f"emuisa1201 dir: {sorted(os.listdir(EMU))}")
hb("DIAG DONE")
