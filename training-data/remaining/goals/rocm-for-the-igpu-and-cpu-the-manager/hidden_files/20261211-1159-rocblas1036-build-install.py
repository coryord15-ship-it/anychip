#!/usr/bin/env python3
"""Stage D: put the adapted raphael logic file into the
rocBLAS source tree (an ADDED data file - git status must
show only that addition, no upstream file modified), clear
the build's Tensile staging so generation reruns, build,
install to the side prefix, and verify the install actually
carries a gfx1036 Tensile library. If the build's own
generation still comes up empty, fall back to the proven
standalone V5 library files and say so."""
import subprocess, time, os, glob, shutil

SRC_LOGIC = os.path.expanduser("~/src/rocm-libraries/projects/rocblas/library/src/blas3/Tensile/Logic/asm_full")
ADAPTED = os.path.expanduser("~/tensile-gfx1036-trial/logic/raphael_Cijk_Ailk_Bjlk_SB.yaml")
OUTV5 = os.path.expanduser("~/tensile-gfx1036-trial/out-V5")
BLD = "~/rocblas-gfx1036-build"
PFX = "~/rocblas-gfx1036-install"
WORK = "~/joe-link/gap-probe"

def run(cmd, timeout=120):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, env=env)
        return p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        return -99, "TIMEOUT"

# Where do the existing gfx1036-matching logic files live?
rc, out = run(f"grep -rl 'gfx1036' {SRC_LOGIC} 2>/dev/null | head -4")
print("EXISTING_1036_FILES: " + out.replace("\n", " | "), flush=True)
dest_dir = os.path.join(SRC_LOGIC, "raphael")
if out:
    first = out.split("\n")[0].strip()
    if first.startswith(SRC_LOGIC):
        dest_dir = os.path.dirname(first)
dest = os.path.join(dest_dir, "raphael_Cijk_Ailk_Bjlk_SB.yaml")
os.makedirs(dest_dir, exist_ok=True)
if os.path.exists(dest):
    print(f"DEST_EXISTS already: {dest}", flush=True)
else:
    shutil.copy(ADAPTED, dest)
    print(f"PLACED: {dest} ({os.path.getsize(dest)} bytes)", flush=True)
rc, out = run("cd ~/src/rocm-libraries && git status --porcelain | head -6")
print("GIT_STATUS_AFTER_PLACE: " + out.replace("\n", " | "), flush=True)

run(f"rm -rf {BLD}/Tensile", 60)
logpath = os.path.join(WORK, "rocblas1036-build2.log")
t0 = time.time()
with open(logpath, "w") as lf:
    p = subprocess.Popen(f"cmake --build {BLD} -j 16", shell=True, stdout=lf, stderr=subprocess.STDOUT)
    while p.poll() is None:
        el = time.time() - t0
        if el > 6300:
            p.kill()
            print("BUILD: killed at 6300s cap", flush=True)
            break
        tail = run(f"tail -1 {logpath}", 15)[1][-110:]
        print(f"PROGRESS BUILD {int(el)}s: {tail}", flush=True)
        try:
            p.wait(timeout=45)
        except subprocess.TimeoutExpired:
            pass
print(f"BUILD_RC: {p.returncode} elapsed={int(time.time()-t0)}s", flush=True)

def install_lib_count():
    rc, out = run(f"find {PFX} -iname '*gfx1036*' | wc -l; find {PFX} -iname 'TensileLibrary*gfx1036*' | head -4; ls {PFX}/lib/librocblas* 2>/dev/null | head -3", 60)
    return out

if p.returncode == 0:
    rc, out = run(f"cmake --install {BLD} 2>&1 | tail -2", 900)
    print(f"INSTALL rc={rc}: " + out.replace("\n", " | ")[:240], flush=True)
    inv = install_lib_count()
    print("INSTALL_INVENTORY:\n" + inv, flush=True)
    try:
        n = int(inv.split("\n")[0].strip())
    except Exception:
        n = 0
    if n < 10:
        # Fallback: the standalone V5 generation is proven; carry its library in.
        libs = glob.glob(os.path.join(OUTV5, "**", "TensileLibrary*"), recursive=True)
        hsacos = glob.glob(os.path.join(OUTV5, "**", "*.hsaco"), recursive=True) + glob.glob(os.path.join(OUTV5, "**", "*.co"), recursive=True)
        print(f"FALLBACK_TRIGGERED: install gfx1036 files={n}; standalone libs={[os.path.basename(x) for x in libs]} hsaco/co={len(hsacos)}", flush=True)
        libdirs = [d for d in glob.glob(PFX + "/lib/**/library", recursive=True) + glob.glob(PFX + "/lib/rocblas/library")]
        print("LIBDIRS: " + " | ".join(libdirs), flush=True)
        if libdirs:
            tgt = libdirs[0]
            for f in libs + hsacos:
                shutil.copy(f, tgt)
            print("FALLBACK_COPIED into " + tgt, flush=True)
            print("INSTALL_INVENTORY_AFTER_FALLBACK:\n" + install_lib_count(), flush=True)
print("DONE_STAGE_D", flush=True)
