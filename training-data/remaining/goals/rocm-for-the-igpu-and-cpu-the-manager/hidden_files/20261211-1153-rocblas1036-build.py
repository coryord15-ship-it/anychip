#!/usr/bin/env python3
"""rocBLAS for gfx1036, stage B: verify Tensile actually
has kernel logic for gfx1036 (manifest non-empty), then
build + install into the side prefix and count the
resulting gfx1036 Tensile library files. If the manifest
is empty, stop and say so - the navi21 adaptation has to
come first, do not burn an hour building an empty library."""
import subprocess, time, os, glob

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

rc, man = run(f"wc -l {BLD}/Tensile/library/gfx1036/TensileManifest.txt 2>/dev/null; ls -la {BLD}/Tensile/library/gfx1036/ 2>/dev/null | head -6", 30)
print("MANIFEST: " + man.replace("\n", " | "), flush=True)
lines = 0
try:
    lines = int(man.split()[0])
except Exception:
    pass
if lines < 10:
    print("MANIFEST_EMPTY: Tensile has no gfx1036 logic - adaptation needed before building", flush=True)
    print("DONE_STAGE_B", flush=True)
    raise SystemExit(0)

logpath = os.path.join(WORK, "rocblas1036-build.log")
t0 = time.time()
with open(logpath, "w") as lf:
    p = subprocess.Popen(f"cmake --build {BLD} -j 16", shell=True, stdout=lf, stderr=subprocess.STDOUT)
    while p.poll() is None:
        el = time.time() - t0
        if el > 6600:
            p.kill()
            print("BUILD: killed at 6600s cap", flush=True)
            break
        tail = run(f"tail -1 {logpath}", 15)[1][-110:]
        print(f"PROGRESS BUILD {int(el)}s: {tail}", flush=True)
        try:
            p.wait(timeout=45)
        except subprocess.TimeoutExpired:
            pass
print(f"BUILD_RC: {p.returncode} elapsed={int(time.time()-t0)}s", flush=True)
if p.returncode == 0:
    rc, out = run(f"cmake --install {BLD} 2>&1 | tail -3", 600)
    print(f"INSTALL rc={rc}: " + out.replace("\n", " | ")[:300], flush=True)
    rc, out = run(f"ls {PFX}/lib/librocblas* 2>/dev/null; find {PFX} -iname '*gfx1036*' | wc -l; find {PFX} -iname '*gfx1036*' | head -6", 60)
    print("INSTALLED:\n" + out[:900], flush=True)
print("DONE_STAGE_B", flush=True)
