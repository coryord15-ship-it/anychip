#!/usr/bin/env python3
"""Lane2 job01: recon. Step1 (index0).
- 5700 XT power/control=on both functions.
- Versions: ROCm, per-library .so presence + version strings.
- Arch inventory: code objects inside each .so (roc-obj-ls / llvm-objdump offloading),
  data/kernel-db dirs per library.
- Host python: numpy/scipy/torch availability for CPU references.
- Device enumeration native (no masks, no overrides).
"""
import json, os, subprocess, time, glob
os.nice(10)
os.environ.setdefault("OMP_NUM_THREADS","8")
D="~/hunt-libs"; os.makedirs(D,exist_ok=True)
PH="~/joe-link/hunt-libs-phases.json"
def out(s=""): print(s,flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")
def flip(i,state,note):
    try:
        d=json.load(open(PH)); d["items"][i]["state"]=state; d["items"][i]["note"]=note
        d["updated"]=time.strftime("%Y-%m-%dT%H:%M:%S"); json.dump(d,open(PH,"w"),indent=1)
    except Exception as e: out(f"FLIP FAIL {e}")
def run(cmd,timeout=300,env=None):
    e=dict(os.environ)
    if env: e.update(env)
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout,env=e)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
flip(0,"running","Job hunt-libs-01: recon - versions + arch code/data inventory for hipFFT, hipSOLVER, rocSPARSE, MIOpen, rocRAND (stock /opt/rocm).")
# --- power ---
for fn in ["0000:07:00.0","0000:07:00.1"]:
    p=f"/sys/bus/pci/devices/{fn}/power/control"
    rc,o=run(f"cat {p}"); v=o.strip(); out(f"POWER {fn} control={v}")
    if v!="on":
        rc2,o2=run(f"echo on | sudo tee {p}"); out(f"POWERSET {fn} rc={rc2} {o2.strip()}")
        rc,o=run(f"cat {p}"); out(f"POWER {fn} after={o.strip()}")
# --- versions ---
rc,o=run("cat /opt/rocm/.info/version 2>/dev/null; echo ---; hipcc --version 2>&1 | head -3; echo ---; ls /opt/rocm/lib/ | head -100")
out("ROCM VERSION + LIB LIST:\n"+o)
rc,o=run("python3 -c \"import sys; print(sys.version)\"; python3 -c \"import numpy; print('numpy',numpy.__version__)\" 2>&1; python3 -c \"import scipy; print('scipy',scipy.__version__)\" 2>&1; python3 -c \"import torch; print('torch',torch.__version__)\" 2>&1 | head -2")
out("HOST PYTHON:\n"+o)
for venv in ["~/gpu-venv","~/venv"]:
    if os.path.isdir(venv):
        rc,o=run(f"{venv}/bin/python -c \"import numpy,scipy; print('venv numpy',numpy.__version__,'scipy',scipy.__version__)\" 2>&1 | head -3")
        out(f"VENV {venv}:\n"+o)
# --- devices native ---
rc,o=run("rocm-smi --showproductname 2>/dev/null | head -30; echo ---; /opt/rocm/bin/rocm_agent_enumerator 2>/dev/null")
out("DEVICES:\n"+o)
# --- tools ---
rc,o=run("ls /opt/rocm/bin/roc-obj-ls /opt/rocm/bin/roc-obj-extract /opt/rocm/llvm/bin/llvm-objdump /opt/rocm/llvm/bin/llvm-readelf 2>&1; which roc-obj-ls llvm-objdump 2>&1")
out("OBJ TOOLS:\n"+o)
LIBS={
 "hipFFT":   ["libhipfft.so","librocfft.so"],
 "hipSOLVER":["libhipsolver.so","librocsolver.so"],
 "rocSPARSE":["librocsparse.so"],
 "MIOpen":   ["libMIOpen.so"],
 "rocRAND":  ["librocrand.so","libhiprand.so"],
}
def arch_inventory(path):
    """Return dict arch->count of code objects, plus raw evidence lines."""
    res={}
    # roc-obj-ls
    rc,o=run(f"/opt/rocm/bin/roc-obj-ls -v '{path}' 2>&1 | head -200",timeout=120)
    txt=o
    for arch in ["gfx1010","gfx1201","gfx1036","gfx942","gfx950","gfx1100","gfx1200"]:
        c=txt.count(arch)
        if c: res[arch]=c
    return res, txt[:3000]
for lib,sos in LIBS.items():
    out(f"\n===== LIB {lib} =====")
    for so in sos:
        paths=sorted(glob.glob(f"/opt/rocm/lib/{so}*"))
        out(f"{so}: files={paths}")
        for p in paths:
            if os.path.islink(p): out(f"  {p} -> {os.readlink(p)}"); continue
            rc,o=run(f"ls -l '{p}'; file '{p}' 2>/dev/null | head -1")
            out("  "+o.strip().replace("\n","\n  "))
            res,raw=arch_inventory(p)
            out(f"  ROC-OBJ-LS arch-mentions for {os.path.basename(p)}: {res}")
            out(f"  ROC-OBJ-LS raw(head): {raw[:1200]}")
    # headers
    rc,o=run(f"ls /opt/rocm/include/ | grep -i -E '{lib.split('hip')[ -1].lower() if False else ''}' ; ls -d /opt/rocm/include/*{lib[3:].lower() if lib.startswith('hip') else lib.lower()}* /opt/rocm/include/{lib.lower()} 2>/dev/null | head")
    out(f"headers probe {lib}: {o.strip()[:500]}")
# explicit header dirs
rc,o=run("ls /opt/rocm/include/ | sort")
out("\nINCLUDE DIRS:\n"+o)
# --- data / db dirs ---
for pat in ["/opt/rocm/share/*","/opt/rocm/lib/*miopen*","/opt/rocm/share/miopen/**","/opt/rocm/lib/rocfft*","/opt/rocm/share/rocfft/**","/opt/rocm/lib/rocsparse*","/opt/rocm/share/rocrand*"]:
    rc,o=run(f"ls -la {pat} 2>/dev/null | head -40; echo ---count; ls {pat} 2>/dev/null | wc -l")
    out(f"DIR {pat}:\n{o[:2000]}")
rc,o=run("find /opt/rocm/share -maxdepth 2 -type d 2>/dev/null | sort; echo ===; find /opt/rocm -maxdepth 3 -iname '*miopen*' 2>/dev/null | head -30; echo ===; find /opt/rocm -maxdepth 4 -iname '*tensile*' -o -maxdepth 4 -iname '*kernel*db*' 2>/dev/null | head -20")
out("SHARE TREE:\n"+o[:4000])
# MIOpen db detail
rc,o=run("ls /opt/rocm/share/miopen/db/ 2>/dev/null | head -60; echo ===counts-by-arch; ls /opt/rocm/share/miopen/db/ 2>/dev/null | sed -E 's/.*(gfx[0-9]+).*/\\1/' | sort | uniq -c | head -30")
out("MIOPEN DB:\n"+o[:3000])
flip(0,"done","Job hunt-libs-01: recon done - versions, .so inventory, roc-obj-ls arch mentions, data/db dirs, host numpy/scipy availability all in job output + record-lane2. (Per-cell verdicts come from caller jobs 02+.)")
out("JOB01 DONE")
