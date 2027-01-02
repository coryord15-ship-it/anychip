#!/usr/bin/env python3
# rocJPEG/rocDecode job 08: rocDecode configure + build + install.
# Side prefix ~/rocdecode-install; GPU_TARGETS gfx1201;gfx1010 attempted;
# first verbatim error captured on any failure. Stock /opt/rocm untouched.
import os, subprocess, time
os.environ.setdefault("OMP_NUM_THREADS", "8")
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=300):
    try:
        r = subprocess.run("set -o pipefail; " + cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
import base64
try:
    open('~/joe-link/opt-rocjpeg-phases.json', 'wb').write(base64.b64decode('TRAINING_PAYLOAD payloads/391d7d404c729874.b64.txt'))
    print('phases box copy updated: rocJPEG done, rocDecode running', flush=True)
except Exception as ex:
    print(f'phases write failed: {ex}', flush=True)
SRC = "~/src/rocDecode"; BLD = "~/rocdecode-build"; PFX = "~/rocdecode-install"
LOG = "~/rocdecode-build.log"
hb("rocDecode configure")
rc, o = run(f"rm -rf {BLD} {PFX}; cmake -S {SRC} -B {BLD} -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX={PFX} -DGPU_TARGETS='gfx1201;gfx1010' -DCMAKE_PREFIX_PATH=/opt/rocm > {LOG}.cfg 2>&1", timeout=900)
out(f"CFG_RC={rc}")
rc2, o = run(f"tail -20 {LOG}.cfg")
out("== configure tail ==\n" + o)
if rc != 0:
    rc2, o = run(f"grep -n -iE 'error|fatal' {LOG}.cfg | head -10")
    out("== configure errors ==\n" + o)
    out("[done] rocjpeg-08 CFG_FAILED")
    raise SystemExit
hb("rocDecode build (background inside job, heartbeat poll)")
run(f"rm -f {LOG}.done; nohup bash -c 'cmake --build {BLD} -j8 > {LOG} 2>&1; echo BUILD_RC=$? > {LOG}.done' >/dev/null 2>&1 &")
t0 = time.time(); last = ""
while time.time() - t0 < 4200:
    rc, o = run(f"cat {LOG}.done 2>/dev/null || echo RUNNING; grep -oE '\\[ *[0-9]+/[0-9]+\\]' {LOG} 2>/dev/null | tail -1; grep -c 'error:' {LOG} 2>/dev/null")
    if "BUILD_RC=" in o:
        out("build finished: " + o.replace("\n", " | "))
        break
    cur = o.replace("\n", " | ")
    if cur != last: hb("build progress: " + cur); last = cur
    time.sleep(45)
else:
    out("BUILD STILL RUNNING after 4200s — log tail:")
    rc, o = run(f"tail -5 {LOG}")
    out(o)
    out("[done] rocjpeg-08 BUILD_TIMEOUT")
    raise SystemExit
rc, o = run(f"cat {LOG}.done")
if "BUILD_RC=0" not in o:
    rc, o = run(f"n=$(grep -n -m1 'error:' {LOG} | cut -d: -f1); if [ -n \"$n\" ]; then sed -n \"$((n>25?n-25:1)),$((n+5))p\" {LOG}; fi; grep -E 'FAILED:' {LOG} | head -5")
    out("== first error context ==\n" + o[-4500:])
    out("[done] rocjpeg-08 BUILD_FAILED")
    raise SystemExit
hb("rocDecode install")
rc, o = run(f"cmake --install {BLD} > {LOG}.inst 2>&1; echo INST_RC=$?; tail -3 {LOG}.inst; echo ---; find {PFX} -name '*.so*' | head; ls {PFX}/include/rocdecode 2>/dev/null | head -6; du -sh {PFX}")
out(o)
rc, o = run("ls /opt/rocm/lib/ | grep -iE 'rocjpeg|rocdecode' || echo STOCK_STILL_CLEAN")
out("stock check: " + o)
out("[done] rocjpeg-08-rocdecode-build")
