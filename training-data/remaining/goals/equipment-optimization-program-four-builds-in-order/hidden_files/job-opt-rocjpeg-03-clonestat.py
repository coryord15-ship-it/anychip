#!/usr/bin/env python3
# rocJPEG/rocDecode job 03: wait for the detached clones, then inventory both
# trees — README requirements, CMake dependency + GPU-target handling, samples.
import os, subprocess, time
try: os.nice(10)
except Exception: pass
def out(s=""): print(s, flush=True)
def hb(s): print(f"[hb] {s}", flush=True)
def run(cmd, timeout=180):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return r.returncode, ((r.stdout or "") + (r.stderr or "")).strip()
    except Exception as ex:
        return -9, f"ERR {ex}"
LOG = "~/rocjpeg-clone.log"
hb("clone status wait")
t0 = time.time()
while time.time() - t0 < 1500:
    rc, o = run(f"grep -E 'CLONE_RC' {LOG} 2>/dev/null; du -sh ~/src/rocJPEG ~/src/rocDecode 2>/dev/null")
    if "ROCJPEG_CLONE_RC=" in o and "ROCDECODE_CLONE_RC=" in o:
        out("clones finished:\n" + o)
        break
    hb("waiting: " + o.replace("\n", " | ")[:200])
    time.sleep(45)
else:
    out("TIMEOUT waiting for clones; log tail:")
    rc, o = run(f"tail -5 {LOG}")
    out(o)
for repo in ("rocJPEG", "rocDecode"):
    hb(f"{repo} tree recon")
    rc, o = run(f"cd ~/src/{repo} && git log --oneline -1 && git describe --tags 2>/dev/null; ls")
    out(f"== {repo} top ==\n" + o)
    rc, o = run(f"grep -iE 'require|depend|libva|ffmpeg|turbo|mesa|version' ~/src/{repo}/README.md 2>/dev/null | head -25")
    out(f"== {repo} README requirements ==\n" + o)
    rc, o = run(f"grep -nE 'find_package|pkg_check_modules|GPU_TARGETS|AMDGPU_TARGETS|find_library' ~/src/{repo}/CMakeLists.txt | head -30")
    out(f"== {repo} CMake deps/targets ==\n" + o)
    rc, o = run(f"ls ~/src/{repo}/samples 2>/dev/null | head; ls ~/src/{repo}/tests 2>/dev/null | head -6; find ~/src/{repo} -name '*.jpg' -o -name '*.h264' -o -name '*.mp4' 2>/dev/null | head -5")
    out(f"== {repo} samples/tests/media ==\n" + o)
out("[done] rocjpeg-03-clonestat")
