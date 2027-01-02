#!/usr/bin/env python3
"""Stage C1: adapt navi21 Tensile logic for gfx1036 (the
L4 playbook that worked for gfx1010) and run a standalone
TensileCreateLibrary trial BEFORE touching the rocBLAS
build. Recon first: what are the 'raphael' files stage A
saw, and what is the iGPU's PCI device id (the logic file
carries a Device field that must match)."""
import subprocess, os, re, json, shutil

HOME = os.path.expanduser("~")
LOGIC = os.path.expanduser("~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full")
TRIAL = os.path.join(HOME, "tensile-gfx1036-trial")
VENV = os.path.join(HOME, "tensile-venv")

def run(cmd, timeout=120, cap=1200):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[:cap] if out else "(no output)", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT {timeout}s", flush=True)
        return -999, ""

print("=== RAPHAEL/GFX1036 FILES IN LOGIC TREE ===", flush=True)
run(f"grep -rl 'gfx1036' {LOGIC} 2>/dev/null | head -8; ls {LOGIC} | tr '\\n' ' '", cap=900)
print("=== ARCH NAMES IN RAPHAEL FILES ===", flush=True)
run(f"for f in $(grep -rl 'gfx1036' {LOGIC} 2>/dev/null | head -3); do echo \"-- $f\"; grep -m2 -E 'ArchitectureName|Device ' \"$f\"; done", cap=900)
print("=== IGPU DEVICE ID ===", flush=True)
rc, lspci_out = run("lspci -nn 2>/dev/null | grep -i -E 'VGA|Display' ", cap=900)
run("/opt/rocm/bin/rocminfo 2>/dev/null | grep -B4 -A10 'gfx1036' | head -34", cap=1100)
dev_id = None
for line in lspci_out.splitlines():
    if "Radeon" in line and ("Raphael" in line or "Rembrandt" in line or "Phoenix" in line):
        m = re.search(r"\[1002:([0-9a-f]{4})\]", line)
        if m:
            dev_id = m.group(1)
print(f"IGPU_DEV_CANDIDATE: {dev_id}", flush=True)

print("=== NAVI21 LOGIC INVENTORY ===", flush=True)
run(f"ls {LOGIC}/navi21/ | head -20", cap=800)

print("=== ADAPT ===", flush=True)
src = os.path.join(LOGIC, "navi21", "navi21_Cijk_Ailk_Bjlk_SB.yaml")
logic_dir = os.path.join(TRIAL, "logic")
os.makedirs(logic_dir, exist_ok=True)
if not os.path.exists(src):
    print(f"SRC MISSING {src}", flush=True)
else:
    with open(src, errors="ignore") as f:
        txt = f.read()
    adapted = txt.replace("navi21", "raphael").replace("gfx1030", "gfx1036")
    if dev_id:
        adapted = adapted.replace("Device 73a2", f"Device {dev_id}")
    dst = os.path.join(logic_dir, "raphael_Cijk_Ailk_Bjlk_SB.yaml")
    with open(dst, "w") as f:
        f.write(adapted)
    print(f"ADAPTED {dst} gfx1036={adapted.count('gfx1036')} raphael={adapted.count('raphael')} dev_left_73a2={adapted.count('73a2')} dev_new={adapted.count(dev_id) if dev_id else 0}", flush=True)

print("=== GENERATION TRIAL ===", flush=True)
py = os.path.join(VENV, "bin", "python")
if not os.path.exists(py):
    run(f"python3 -m venv {VENV} 2>&1 | tail -2; {VENV}/bin/pip install -q msgpack joblib rich pyyaml 2>&1 | tail -2", timeout=600, cap=400)
tensile_dir = os.path.expanduser("~/src/rocm-libraries/shared/tensile")
out_dir = os.path.join(TRIAL, "out-default")
shutil.rmtree(out_dir, ignore_errors=True)
logf = os.path.join(TRIAL, "gen-default.log")
cmd = (f"cd {tensile_dir} && timeout 900 {py} Tensile/bin/TensileCreateLibrary "
       f"--architecture=gfx1036 --library-format=msgpack --no-enumerate "
       f"{logic_dir} {out_dir} HIP > {logf} 2>&1; echo GENRC=$?")
rc, out = run(cmd, timeout=1000, cap=300)
logtxt = ""
if os.path.exists(logf):
    with open(logf, errors="ignore") as f:
        logtxt = f.read()
errs = [ln.strip()[:150] for ln in logtxt.splitlines() if re.search(r"(?i)error|unknown|fail|exception|traceback", ln)][:5]
tail = [ln for ln in logtxt.splitlines() if ln.strip()][-4:]
nfiles = nhsaco = nlib = 0
for root, _d, files in os.walk(out_dir):
    nfiles += len(files)
    nhsaco += sum(1 for x in files if x.endswith((".hsaco", ".co")))
    nlib += sum(1 for x in files if "TensileLibrary" in x or x.endswith(".dat"))
print(f"TRIAL: files={nfiles} hsaco/co={nhsaco} libfiles={nlib} errs={errs} tail={tail}", flush=True)
print("DONE_STAGE_C1", flush=True)
