import subprocess, os, time
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
def stream(cmd, t=420, env=None):
    e = dict(os.environ); e.update(env or {})
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=e, bufsize=1)
    start = time.time(); killed = False
    try:
        for line in p.stdout:
            print(line, end="", flush=True)
            if time.time() - start > t:
                p.kill(); killed = True; break
    finally:
        try: rc = p.wait(timeout=15)
        except Exception: p.kill(); rc = p.wait()
    print(f"STREAM_RC {rc} killed_by_stream_timeout={killed}", flush=True)
W="~/fsr-work"
sec("CLEAN + POWER + FRESH EXE")
print(run(f"WINEPREFIX={W}/pfx {W}/proton-ge/files/bin/wineserver -k 2>/dev/null; sleep 1; pkill -x wineserver; pkill -x fsrhost.exe; cp {W}/host/fsrhost.exe {W}/run-stock/fsrhost.exe; ls -la {W}/run-stock/fsrhost.exe"))
sec("CONTROL RUN: stock DLLs on RX 9070 XT (0x7550), auto")
stream(f"cd {W}/run-stock && timeout 400 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-stock\\amd_fidelityfx_loader_vk.dll' ctrl9070 auto 'Z:\\home\\cory\\fsr-work\\run-stock\\ctrl9070.bmp' 0x7550 '9070 XT'", t=420,
       env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all"})
print("[done] fsr-control9070", flush=True)
time.sleep(10)
