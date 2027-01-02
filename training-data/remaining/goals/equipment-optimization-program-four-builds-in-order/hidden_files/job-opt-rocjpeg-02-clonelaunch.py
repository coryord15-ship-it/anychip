#!/usr/bin/env python3
# rocJPEG/rocDecode job 02: launch DETACHED shallow clones of both source repos
# at tag rocm-7.2.4 (matches installed ROCm 7.2.4), then exit immediately —
# the transfer never holds the job slot (Cory's download rule).
import os, subprocess, time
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
LOG = "~/rocjpeg-clone.log"
PIDF = "~/rocjpeg-clone.pid"
hb("clone launcher start")
rc, o = run(f"if [ -f {PIDF} ]; then p=$(cat {PIDF}); kill -0 $p 2>/dev/null && echo ALIVE $p || echo DEAD; else echo NOPID; fi; ls -d ~/src/rocJPEG ~/src/rocDecode 2>/dev/null || echo NO_DIRS_YET")
out("pre-state: " + o)
if "ALIVE" in o:
    out("clone already running; not relaunching")
else:
    script = (
        f"echo $$ > {PIDF}; "
        "cd ~/src && "
        "rm -rf rocJPEG rocDecode; "
        "git clone --depth 1 --branch rocm-7.2.4 https://github.com/ROCm/rocJPEG.git rocJPEG >> " + LOG + " 2>&1; echo ROCJPEG_CLONE_RC=$? >> " + LOG + "; "
        "git clone --depth 1 --branch rocm-7.2.4 https://github.com/ROCm/rocDecode.git rocDecode >> " + LOG + " 2>&1; echo ROCDECODE_CLONE_RC=$? >> " + LOG + "; "
        f"rm -f {PIDF}"
    )
    rc, o = run(f"nohup bash -c '{script}' > /dev/null 2>&1 & echo LAUNCHED")
    out(o)
    time.sleep(10)
    rc, o = run(f"cat {PIDF} 2>/dev/null; tail -3 {LOG} 2>/dev/null")
    out("post-launch: " + o)
out("[done] rocjpeg-02-clonelaunch (detached clones running in background)")
