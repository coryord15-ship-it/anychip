import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
sec("CLONE STATE")
print(run("pgrep -a 'git clone' || echo CLONE_NOT_RUNNING; tail -3 ~/fsr-work/ffx-clone.log; du -sh ~/src/FidelityFX-SDK 2>/dev/null; ls ~/src/FidelityFX-SDK 2>/dev/null | head -30"))
sec("OPTISCALER ARCHIVE")
print(run("ls -la ~/fsr-work/; echo expected size 70418897; which bsdtar; python3 -c 'import py7zr; print(\"py7zr OK\")' 2>&1 | head -1"))
sec("DISK")
print(run("df -h /home | tail -1"))
print("[done] fsr-acquire-poll", flush=True)
import time; time.sleep(10)
