import subprocess, os, time
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
W="~/fsr-work"; LOG=f"{W}/host-trace.log"
sec("CLEAN LEFTOVERS")
print(run(f"WINEPREFIX={W}/pfx {W}/proton-ge/files/bin/wineserver -k 2>/dev/null; sleep 1; pkill -x wineserver; pkill -x fsrhost.exe; echo CLEANED"))
sec("LAUNCH HOST IN BACKGROUND (trace to file)")
print(run(f"cd {W}/run-stock && rm -f {LOG} && WINEPREFIX={W}/pfx WINEDEBUG=+vulkan DISPLAY= nohup {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-stock\\amd_fidelityfx_loader_vk.dll' stock auto 'Z:\\home\\cory\\fsr-work\\run-stock\\stock.bmp' > {LOG} 2>&1 & echo LAUNCHED"))
sec("WAIT 45s THEN INSPECT")
print(run("sleep 45; ps -eo pid,etime,stat,comm | grep -iE 'wine|fsrhost' | grep -v grep || echo NO_WINE_PROCS"))
print(run("PID=$(pgrep -x fsrhost.exe | head -1); echo FSRHOST_PID=$PID; [ -n \"$PID\" ] && cat /proc/$PID/status | grep -E 'State|Threads'; [ -n \"$PID\" ] && sudo -n cat /proc/$PID/stack 2>/dev/null | head -8; for T in $(ls /proc/$PID/task 2>/dev/null | head -6); do echo \"task $T state=$(cut -d' ' -f3 /proc/$PID/task/$T/stat 2>/dev/null) wchan=$(cat /proc/$PID/task/$T/wchan 2>/dev/null)\"; done"))
sec("HOST MARKER LINES FROM TRACE LOG")
print(run(f"grep -aE 'HOST_START|STAGE_|RESULT|VKDEV|SELECTED|FFX|CREATE|VERSION|DISPATCH' {LOG} | head -30; echo MARKERS_DONE"))
sec("LAST REAL VULKAN CALLS (init spam excluded)")
print(run(f"grep -a 'trace:vulkan:' {LOG} | grep -av 'init_physical_device' | tail -20; echo CALLS_DONE; wc -l {LOG}"))
sec("KILL ALL")
print(run(f"WINEPREFIX={W}/pfx {W}/proton-ge/files/bin/wineserver -k 2>/dev/null; sleep 1; pkill -x wineserver; pkill -x fsrhost.exe; echo KILLED"))
print("[done] fsr-forensics", flush=True)
time.sleep(10)
