#!/usr/bin/env python3
"""Lane 3: confirm S2 (TN) default solution index by rocprof kernel-name match
(default from job 05: Cijk_Alik_Bljk_HSS_BH_HA_S_UserArgs MT128x128x32 EPS1, no Bias)."""
import csv, glob, json, os, subprocess, time
os.nice(10)
HOME = "~"; WORK = f"{HOME}/hunt-picks"
PH = f"{HOME}/joe-link/hunt-picks-phases.json"
def out(s=""): print(s, flush=True)
def flip(idx, state, note=None):
    try:
        d = json.load(open(PH)); d["items"][idx]["state"] = state
        if note is not None: d["items"][idx]["note"] = note
        d["updated"] = time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d, open(PH, "w"), indent=1)
    except Exception as e: out(f"flip fail: {e!r}")
def run(cmd, timeout=900, env=None):
    e = dict(os.environ); e["TENSILE_AUTO_GSU_ALGO"] = "1"; e.update(env or {})
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, cwd=WORK)
    return (p.stdout or "") + (p.stderr or "")
def kernel_of(tag, args):
    run(f"rm -rf tr-{tag}")
    run(f"rocprofv3 --kernel-trace --output-format csv --output-directory tr-{tag} --output-file kt -- ./roc_gemm3 {args} 2>&1 | tail -1")
    names = []
    for f in glob.glob(f"{WORK}/tr-{tag}/*kernel_trace*.csv"):
        for row in csv.DictReader(open(f, errors="replace")):
            nm = row.get("Kernel_Name", "")
            if nm and "fillBuffer" not in nm and nm not in names: names.append(nm)
    for nm in names: out(f"{tag}: {nm}")
    return names
kernel_of("s2-default", "4096 512 4096 T N 3 1 0 0 ex")
kernel_of("s2-force88789", "4096 512 4096 T N 3 1 0 88789 ex")
kernel_of("s2-force88788", "4096 512 4096 T N 3 1 0 88788 ex")
flip(6, "done", "NOTHING TO INSTALL - no A/B winners at any shape. Mechanism evidence (job hunt-picks-13): ROCBLAS_TENSILE_LIBPATH=<empty> changes nothing (same kernel, 97.9 TF) - the classic rocBLAS tables do not serve these GEMMs; HIPBLASLT_TENSILE_LIBPATH=<empty> changes the pick to a generic fallback kernel and collapses speed 97.9 -> 9.47 TF - the delegated hipBLASLt table IS the steering surface for rocBLAS callers, and the survey's ~/hipblaslt-override route is where a winner would have been installed.")
flip(7, "running", "Writing record-lane3-rocblas-picks.md.")
out("S2 DEFAULT CHECK DONE")
