#!/usr/bin/env python3
# rocJPEG/rocDecode series job 01: recon. Box inventory for the build attempts:
# stock baseline, GPU name-asserts, 5700 power/control=on, dependency inventory,
# existing trees, disk, and the upstream refs matching ROCm 7.2.
import os, subprocess
os.environ.setdefault("OMP_NUM_THREADS", "8")
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"

hb("rocjpeg-01-recon start")
rc, o = run("whoami; hostname; date; cat /opt/rocm/.info/version 2>/dev/null || echo NO_VERSION_FILE")
out("== identity ==\n" + o)

hb("stock baseline")
rc, o = run("ls /opt/rocm/lib/ | grep -iE 'rocjpeg|rocdecode' || echo NO_LIBS_IN_STOCK; ls /opt/rocm/include/ | grep -iE 'rocjpeg|rocdecode' || echo NO_INCLUDE_IN_STOCK; find /opt/rocm -iname '*rocjpeg*' -o -iname '*rocdecode*' | head -5; echo FIND_END")
out("== stock baseline (both libs must be absent) ==\n" + o)

hb("gpu inventory")
rc, o = run("/opt/rocm/bin/rocminfo 2>/dev/null | grep -E '^(  Name|  Marketing Name|Agent )' | head -30")
out("== rocminfo agents ==\n" + o)
rc, o = run("/opt/rocm/bin/rocm-smi --showproductname 2>/dev/null | head -15 || echo NO_SMI")
out("== rocm-smi ==\n" + o)

hb("5700 power control")
rc, o = run("for f in 0000:07:00.0 0000:07:00.1; do echo -n \"$f: \"; cat /sys/bus/pci/devices/$f/power/control 2>/dev/null || echo MISSING; done")
out("== power/control before ==\n" + o)
rc, o = run("for f in 0000:07:00.0 0000:07:00.1; do sudo -n sh -c \"echo on > /sys/bus/pci/devices/$f/power/control\" 2>/dev/null; done; for f in 0000:07:00.0 0000:07:00.1; do echo -n \"$f: \"; cat /sys/bus/pci/devices/$f/power/control; done")
out("== power/control after set-on ==\n" + o)

hb("dependency inventory")
rc, o = run("for t in git cmake ninja make g++ ffmpeg convert vainfo python3; do echo -n \"$t: \"; which $t || echo ABSENT; done; cmake --version | head -1; g++ --version | head -1")
out("== tools ==\n" + o)
rc, o = run("python3 -c 'import PIL; print(\"PIL\", PIL.__version__)' 2>&1 | head -1; python3 -c 'import numpy; print(\"numpy\", numpy.__version__)' 2>&1 | head -1; ls ~/torch1201-venv/bin/python 2>/dev/null && ~/torch1201-venv/bin/python -c 'import PIL, numpy; print(\"venv PIL\", PIL.__version__, \"numpy\", numpy.__version__)' 2>&1 | head -1")
out("== python imaging ==\n" + o)
rc, o = run("dpkg -l 2>/dev/null | grep -iE 'libva|libjpeg|mesa-va|libdrm' | awk '{print $2, $3}' | head -15; echo ---; ls /usr/lib/x86_64-linux-gnu/dri/ 2>/dev/null | grep -i drv_video || echo NO_VA_DRIVERS; ls -d /usr/include/va 2>/dev/null || echo NO_LIBVA_DEV_HEADERS; pkg-config --modversion libva 2>/dev/null || echo NO_PKGCONFIG_LIBVA")
out("== libva / jpeg / mesa ==\n" + o)

hb("trees and disk")
rc, o = run("ls ~/src/ 2>/dev/null; echo ---; ls -d ~/rocjpeg* ~/rocdecode* ~/*rocjpeg* ~/*rocdecode* 2>/dev/null || echo NO_PRIOR_ROCJPEG_ROCDECODE_DIRS; df -h ~ | tail -1; nproc")
out("== trees / disk ==\n" + o)

hb("upstream refs (ROCm 7.2 match)")
for repo in ("rocJPEG", "rocDecode"):
    rc, o = run(f"git ls-remote --tags https://github.com/ROCm/{repo}.git 2>&1 | grep -E '7\\.2' | tail -6; git ls-remote --heads https://github.com/ROCm/{repo}.git 2>&1 | grep -E '7\\.2|rel' | head -6", timeout=180)
    out(f"== {repo} refs ==\n" + o)

out("[done] rocjpeg-01-recon")
