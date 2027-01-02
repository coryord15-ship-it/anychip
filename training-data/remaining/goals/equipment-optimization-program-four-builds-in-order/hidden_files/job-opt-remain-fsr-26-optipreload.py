import subprocess, os, time
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
def stream(cmd, t=300, env=None):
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
W="~/fsr-work"; D=f"{W}/run-optiB"
sec("DEPLOY dxgi.dll proxy + fresh exe into run-optiB")
print(run(f"cp {W}/host/fsrhost.exe {D}/; cp {D}/OptiScaler.dll {D}/dxgi.dll; rm -f {D}/OptiScaler.log; ls -la {D} | grep -E 'dxgi|OptiScaler.dll|fsrhost'"))
sec("NET BEFORE")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -6; echo NET_BEFORE_DONE"))
sec("OPTI B RUN with dxgi.dll preload (force INT8 Lite=3, watermark on)")
stream(f"cd {D} && timeout 280 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-optiB\\amd_fidelityfx_vk.dll' optiBP auto 'Z:\\home\\cory\\fsr-work\\run-optiB\\optiBP.bmp' 0x731f '5700 XT' dxgi.dll", t=300,
       env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "-all"})
sec("OPTISCALER LOG (if any)")
print(run(f"ls -la {D}/*.log 2>/dev/null || echo NO_LOG_FILE; grep -aiE 'fsr ?4|int8|i8|upscaler|created|version|watermark' {D}/*.log 2>/dev/null | head -30; echo LOG_DONE"))
sec("NET AFTER")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -6; echo NET_AFTER_DONE"))
sec("WATERMARK ASCII optiBP (top-left)")
print(run(f"python3 {W}/host/ascii.py {D}/optiBP.bmp 0"))
print("[done] fsr-optipreload", flush=True)
time.sleep(10)
