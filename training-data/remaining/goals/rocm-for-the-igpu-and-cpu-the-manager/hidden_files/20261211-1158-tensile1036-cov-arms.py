#!/usr/bin/env python3
"""Stage C2: rerun the gfx1036 Tensile generation with an
explicit --code-object-version - the C1 failure ('Unknown
CodeObjectVersion None') is the exact one L4 hit on the
5700 and fixed this way (test 105 -> step 7 arms V5/V4/
default). First pin the adapted file's Device field to the
device id the in-tree raphael logic itself carries."""
import subprocess, os, re, shutil

HOME = os.path.expanduser("~")
LOGIC = os.path.expanduser("~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full")
TRIAL = os.path.join(HOME, "tensile-gfx1036-trial")
VENV = os.path.join(HOME, "tensile-venv")

def run(cmd, timeout=120, cap=1000):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        out = (r.stdout + r.stderr).strip()
        print(out[:cap] if out else "(no output)", flush=True)
        return r.returncode, out
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT {timeout}s", flush=True)
        return -999, ""

print("=== DEVICE ID FROM IN-TREE RAPHAEL LOGIC ===", flush=True)
rc, out = run(f"f=$(grep -rl 'gfx1036' {LOGIC} 2>/dev/null | head -1); echo FILE=$f; grep -m3 -E 'Device' \"$f\"", cap=700)
m = re.search(r"Device\s+0x([0-9a-fA-F]+)", out) or re.search(r"Device\s+([0-9a-fA-F]{4})\b", out)
dev = m.group(1).lower() if m else None
print(f"DEV_FROM_TREE: {dev}", flush=True)

adapted_path = os.path.join(TRIAL, "logic", "raphael_Cijk_Ailk_Bjlk_SB.yaml")
if os.path.exists(adapted_path) and dev:
    with open(adapted_path, errors="ignore") as f:
        txt = f.read()
    fixed = re.sub(r"Device\s+0x[0-9a-fA-F]+|Device\s+[0-9a-fA-F]{4}\b", f"Device {dev}", txt, count=0)
    if fixed != txt:
        with open(adapted_path, "w") as f:
            f.write(fixed)
        txt = fixed
    print(f"ADAPTED NOW: gfx1036={txt.count('gfx1036')} dev_{dev}={txt.count(dev)} dev_73a2_left={txt.count('73a2')}", flush=True)

py = os.path.join(VENV, "bin", "python")
tensile_dir = os.path.expanduser("~/src/rocm-libraries/shared/tensile")
logic_dir = os.path.join(TRIAL, "logic")
for cov in ["V5", "V4", "default"]:
    out_dir = os.path.join(TRIAL, f"out-{cov}")
    shutil.rmtree(out_dir, ignore_errors=True)
    logf = os.path.join(TRIAL, f"gen-{cov}.log")
    cmd = (f"cd {tensile_dir} && timeout 900 {py} Tensile/bin/TensileCreateLibrary "
           f"--architecture=gfx1036 --library-format=msgpack --code-object-version={cov} "
           f"--no-enumerate {logic_dir} {out_dir} HIP > {logf} 2>&1; echo GENRC=$?")
    print(f"=== ARM {cov} ===", flush=True)
    run(cmd, timeout=1000, cap=200)
    logtxt = ""
    if os.path.exists(logf):
        with open(logf, errors="ignore") as f:
            logtxt = f.read()
    errs = [ln.strip()[:150] for ln in logtxt.splitlines() if re.search(r"(?i)error|unknown|fail|exception|traceback", ln)][:4]
    tail = [ln for ln in logtxt.splitlines() if ln.strip()][-3:]
    nfiles = nhsaco = nlib = 0
    for root, _d, files in os.walk(out_dir):
        nfiles += len(files)
        nhsaco += sum(1 for x in files if x.endswith((".hsaco", ".co")))
        nlib += sum(1 for x in files if "TensileLibrary" in x or x.endswith(".dat"))
    print(f"ARM {cov}: files={nfiles} hsaco/co={nhsaco} libfiles={nlib} errs={errs} tail={tail}", flush=True)
    if nlib > 0 and nhsaco > 0:
        print(f"GENERATION_OK arm={cov}", flush=True)
        break
print("DONE_STAGE_C2", flush=True)
