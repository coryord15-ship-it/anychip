#!/usr/bin/env python3
# rocJPEG/rocDecode job 04: dependency install per both upstream READMEs.
# AMD libva dev first (README's strong recommendation), stock libva-dev as
# fallback; ffmpeg + libav dev for rocDecode samples/tests and the grade
# reference. Verbatim apt output captured. System -dev packages only;
# /opt/rocm is not touched.
import os, subprocess
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=900):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"

hb("apt policy check")
rc, o = run("apt-cache policy libva-amdgpu-dev libva-dev libva-utils ffmpeg libavcodec-dev 2>/dev/null | grep -E '^[a-z]|Candidate' | head -20")
out("== candidates ==\n" + o)

hb("install libva dev (AMD flavor first)")
rc, o = run("sudo -n apt-get install -y libva-amdgpu-dev libva-utils 2>&1 | tail -6")
out(f"libva-amdgpu-dev install RC={rc}\n" + o)
if rc != 0:
    hb("AMD flavor failed; trying stock libva-dev")
    rc, o = run("sudo -n apt-get update 2>&1 | tail -2; sudo -n apt-get install -y libva-dev libva-utils 2>&1 | tail -6")
    out(f"libva-dev install RC={rc}\n" + o)

hb("install ffmpeg + libav dev")
rc, o = run("sudo -n apt-get install -y ffmpeg libavcodec-dev libavformat-dev libavutil-dev libswscale-dev 2>&1 | tail -6")
out(f"ffmpeg install RC={rc}\n" + o)

hb("verify deps")
rc, o = run("find /usr/include -name 'va.h' -path '*va*' 2>/dev/null | head -3; pkg-config --modversion libva 2>/dev/null || echo NO_PKGCONFIG_LIBVA; ffmpeg -version 2>/dev/null | head -1 || echo NO_FFMPEG; which vainfo || echo NO_VAINFO")
out("== verify ==\n" + o)
rc, o = run("ls /dev/dri/; vainfo --display drm --device /dev/dri/renderD128 2>&1 | head -25")
out("== vainfo renderD128 ==\n" + o)
out("[done] rocjpeg-04-deps")
