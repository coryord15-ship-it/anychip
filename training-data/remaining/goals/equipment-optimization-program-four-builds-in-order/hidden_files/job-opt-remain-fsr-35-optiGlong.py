import subprocess, os, time
def run(c,t=60):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
W="~/fsr-work"; D=f"{W}/run-optiG"; LOG=f"{D}/OptiScaler.log"; OUT=f"{D}/hostG-long.out"
sec("CLEAN + LAUNCH optiG LONG RUN (background, log-tailed)")
print(run(f"WINEPREFIX={W}/pfx {W}/proton-ge/files/bin/wineserver -k 2>/dev/null; sleep 1; pkill -x wineserver; pkill -x fsrhost.exe; rm -f {LOG} {OUT} {D}/optiG.bmp; cd {D} && WINEPREFIX={W}/pfx WINEDEBUG=-all nohup {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-optiG\\amd_fidelityfx_vk.dll' optiG auto 'Z:\\home\\cory\\fsr-work\\run-optiG\\optiG.bmp' 0x731f '5700 XT' dxgi.dll > {OUT} 2>&1 & echo LAUNCHED"))
seen = 0; start = time.time(); done = False
while time.time() - start < 1320:
    time.sleep(45)
    el = int(time.time() - start)
    alive = run("pgrep -x fsrhost.exe | head -1 || echo GONE")
    lines = []
    if os.path.exists(LOG):
        with open(LOG, errors="replace") as f: lines = f.read().splitlines()
    new = lines[seen:]; seen = len(lines)
    gpu = run("rocm-smi --showuse 2>/dev/null | grep -E 'GPU\\[|%\)' | head -8 || echo ROCM_SMI_NA", t=30)
    print(f"--- t={el}s host_alive={alive} log_lines={len(lines)} ---", flush=True)
    for ln in new[-6:]:
        print("LOG>", ln[:150], flush=True)
    print("GPU>", " | ".join(gpu.splitlines()[:4]), flush=True)
    if alive == "GONE":
        done = True; break
print(f"LOOP_END done={done} elapsed={int(time.time()-start)}s", flush=True)
sec("HOST OUTPUT (tail)")
print(run(f"tail -c 2500 {OUT}"))
sec("FINAL LOG KEY LINES")
print(run(f"grep -anE 'Creating new|FSR31Feature|Evaluate|Dispatch|model|Model|INT8|Lite|failed|Failed|\\[E\\]' {LOG} 2>/dev/null | grep -avE 'hkIsSupported|Hook|ini' | tail -25; ls -la {D}/optiG.bmp 2>/dev/null || echo NO_BMP"))
sec("DIFF vs stock (if bmp exists)")
print(run(f"[ -f {D}/optiG.bmp ] && python3 {W}/host/tile2.py {W}/run-stock/stock.bmp {D}/optiG.bmp || echo SKIP_DIFF"))
sec("CLEANUP")
print(run(f"WINEPREFIX={W}/pfx {W}/proton-ge/files/bin/wineserver -k 2>/dev/null; sleep 1; pkill -x wineserver; pkill -x fsrhost.exe; echo CLEANED"))
print("[done] fsr-optiG-long", flush=True)
time.sleep(10)
