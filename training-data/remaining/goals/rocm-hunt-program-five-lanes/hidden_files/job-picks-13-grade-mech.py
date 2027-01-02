#!/usr/bin/env python3
"""Lane 3 steps 6-7 evidence: FP64 grades of the DEFAULT picks at all 4 shapes
(no A/B winners exist to grade), plus the two libpath mechanism probes:
ROCBLAS_TENSILE_LIBPATH=<empty> and HIPBLASLT_TENSILE_LIBPATH=<empty> -
which library actually serves a default rocBLAS GEMM caller?"""
import csv, glob, json, os, subprocess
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
import time
def run(cmd, timeout=1200, env=None):
    e = dict(os.environ); e["TENSILE_AUTO_GSU_ALGO"] = "1"; e.update(env or {})
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=e, cwd=WORK)
    return (p.stdout or "") + (p.stderr or "")

flip(5, "running", "Grading default picks vs FP64 anchor (no A/B winners - all challengers refuted).")
grades = {}
for (m, n, k, ta, tb, tag) in [(2048,2048,2048,'N','N','S1'), (4096,512,4096,'T','N','S2'),
                               (4096,16,4096,'N','N','S3'), (11008,512,4096,'N','N','S4')]:
    o = run(f"./roc_gemm3 {m} {n} {k} {ta} {tb} 3 1 1 0 ex")
    g = [l for l in o.splitlines() if l.startswith(("GRADE", "RESULT"))]
    out(f"{tag}: " + " | ".join(g)); grades[tag] = g
json.dump(grades, open(f"{WORK}/grades-default.json", "w"), indent=1)
flip(5, "done", "No A/B winners to grade (all challengers refuted by interleaved A/B). Default picks graded vs FP64 anchor at all 4 shapes - see hunt-picks-13 log / grades-default.json.")
flip(6, "running", "Install step: no winners to install; running the two libpath mechanism probes to document where a fix WOULD go.")

run("mkdir -p empty-lib")
def kernel_of(tag, env):
    run(f"rm -rf tr-{tag}")
    o = run(f"rocprofv3 --kernel-trace --output-format csv --output-directory tr-{tag} --output-file kt -- ./roc_gemm3 2048 2048 2048 N N 3 1 0 0 ex 2>&1 | tail -2", env=env)
    names = []
    for f in glob.glob(f"{WORK}/tr-{tag}/*kernel_trace*.csv"):
        for row in csv.DictReader(open(f, errors="replace")):
            nm = row.get("Kernel_Name", "")
            if nm and "fillBuffer" not in nm and nm not in names: names.append(nm)
    res_line = [l for l in o.splitlines() if "RESULT" in l or "ERR" in l]
    out(f"{tag}: caller_out={res_line} kernels={[n[:80] for n in names]}")
    return names
kernel_of("mech-rocblaslibpath", {"ROCBLAS_TENSILE_LIBPATH": f"{WORK}/empty-lib"})
kernel_of("mech-hipblasltlibpath", {"HIPBLASLT_TENSILE_LIBPATH": f"{WORK}/empty-lib"})
out("GRADE+MECH DONE")
