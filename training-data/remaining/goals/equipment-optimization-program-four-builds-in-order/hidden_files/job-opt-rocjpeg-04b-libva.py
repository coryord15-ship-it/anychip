#!/usr/bin/env python3
# rocJPEG/rocDecode job 04b: fix the libva dev install — apt-get update, then
# stock libva-dev (AMD flavor has no candidate on this box) + vainfo package.
# Exit codes captured with pipefail this time.
import os, subprocess
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=900):
    try:
        r = subprocess.run("set -o pipefail; " + cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
hb("apt-get update")
rc, o = run("sudo -n apt-get update 2>&1 | tail -3", timeout=600)
out(f"update RC={rc}\n" + o)
hb("install libva-dev + vainfo")
rc, o = run("sudo -n apt-get install -y libva-dev vainfo 2>&1 | tail -8", timeout=600)
out(f"install RC={rc}\n" + o)
if rc != 0:
    rc, o = run("sudo -n apt-get install -y libva-dev libva-utils 2>&1 | tail -8", timeout=600)
    out(f"install fallback RC={rc}\n" + o)
hb("verify")
rc, o = run("find /usr/include -name 'va.h' 2>/dev/null | head -3; pkg-config --modversion libva 2>/dev/null || echo NO_PKGCONFIG; dpkg -l libva-dev 2>/dev/null | tail -1; which vainfo || echo NO_VAINFO")
out("== verify ==\n" + o)
rc, o = run("for d in renderD128 renderD129 renderD130; do echo -n \"$d -> \"; readlink -f /sys/class/drm/$d/device 2>/dev/null; done")
out("== render node -> PCI ==\n" + o)
for dev in ("renderD128", "renderD129", "renderD130"):
    rc, o = run(f"vainfo --display drm --device /dev/dri/{dev} 2>&1 | grep -E 'Driver version|VAProfile' | head -20", timeout=120)
    out(f"== vainfo {dev} ==\n" + o)
out("[done] rocjpeg-04b-libva")
