#!/usr/bin/env python3
"""Lane2 job01b: compact recon summaries (job01 output truncated in tail view).
Per .so: size + unique gfx targets mentioned by roc-obj-ls. MIOpen db full arch list.
Host python refs. Device names/arch strings via a tiny hip probe is deferred to caller jobs;
here rocm_agent_enumerator + rocminfo arch lines."""
import os, subprocess, re, glob
os.nice(10)
def out(s=""): print(s,flush=True)
def run(cmd,timeout=300):
    try:
        r=subprocess.run(cmd,shell=True,capture_output=True,text=True,timeout=timeout)
        return r.returncode,(r.stdout or "")+(r.stderr or "")
    except subprocess.TimeoutExpired:
        return -9,"TIMEOUT"
rc,o=run("cat /opt/rocm/.info/version; python3 -c \"import numpy;print('numpy',numpy.__version__)\" 2>&1; python3 -c \"import scipy;print('scipy',scipy.__version__)\" 2>&1; python3 -c \"import torch;print('torch',torch.__version__)\" 2>&1 | head -1")
out("VER+PY: "+o.replace("\n"," | "))
rc,o=run("/opt/rocm/bin/rocm_agent_enumerator 2>/dev/null; rocminfo 2>/dev/null | grep -E 'Name:|Marketing' | head -12")
out("AGENTS: "+o.replace("\n"," | ")[:800])
SOS=["libhipfft.so","librocfft.so","libhipsolver.so","librocsolver.so","librocsparse.so","libMIOpen.so","librocrand.so","libhiprand.so","librocblas.so","libhipblaslt.so"]
for so in SOS:
    p=f"/opt/rocm/lib/{so}"
    real=os.path.realpath(p)
    sz=os.path.getsize(real) if os.path.exists(real) else -1
    rc,o=run(f"/opt/rocm/bin/roc-obj-ls '{real}' 2>&1 | head -60",timeout=180)
    tgts=sorted(set(re.findall(r"gfx[0-9a-z]+",o)))
    nlines=len(o.splitlines())
    out(f"SO {so} real={os.path.basename(real)} size={sz} roc-obj-ls-lines={nlines} targets={tgts}")
    out(f"  roc-obj-ls head: {o.splitlines()[0][:160] if o.splitlines() else ''}")
    # also count embedded code objects via llvm-objdump offloading if roc-obj-ls empty
    if not tgts:
        rc2,o2=run(f"/opt/rocm/llvm/bin/llvm-objdump --offloading '{real}' 2>&1 | head -40",timeout=180)
        tgts2=sorted(set(re.findall(r"gfx[0-9a-z]+",o2)))
        out(f"  objdump-offloading targets={tgts2} head={o2.splitlines()[0][:160] if o2.splitlines() else ''}")
rc,o=run("ls /opt/rocm/share/miopen/db/ | sed -E 's/_.*//' | sort | uniq -c")
out("MIOPEN DB arch prefixes:\n"+o)
rc,o=run("ls /opt/rocm/share/miopen/db/ | grep -E 'gfx1010|gfx1201|gfx11|gfx12' | head; echo none-above-means-absent; ls /opt/rocm/lib/ | grep -iE 'miopen|rocfft|rocsolver|rocsparse|rocrand|hiprand|hipfft|hipsolver' ")
out("MIOPEN gfx1010/1201 db files + lib dir:\n"+o)
rc,o=run("ls /opt/rocm/include/hipfft /opt/rocm/include/hipsolver /opt/rocm/include/rocsparse /opt/rocm/include/miopen /opt/rocm/include/rocrand /opt/rocm/include/hiprand 2>&1 | head -40")
out("HEADERS:\n"+o)
out("JOB01B DONE")
