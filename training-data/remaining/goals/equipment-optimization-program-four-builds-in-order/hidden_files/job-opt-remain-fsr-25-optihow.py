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
W="~/fsr-work"; O=f"{W}/optiscaler-0.9.5"
sec("SETUP_LINUX.SH full (part 1)")
print(run(f"sed -n '1,90p' {O}/setup_linux.sh"))
sec("INI [ProcessFilter] + [Hooks] + [InitFlags]")
print(run(f"sed -n '1334,1400p' {O}/OptiScaler.ini; echo ----; sed -n '997,1030p' {O}/OptiScaler.ini; echo ----; sed -n '1176,1210p' {O}/OptiScaler.ini"))
sec("OPTI B RERUN with +loaddll (does OptiScaler.dll load?)")
stream(f"cd {W}/run-optiB && timeout 200 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-optiB\\amd_fidelityfx_vk.dll' optiB2 auto 'Z:\\home\\cory\\fsr-work\\run-optiB\\optiB2.bmp' 2>&1 | grep -aiE 'optiscaler|HOST_START|RESULT|VERSION id|PROVIDER' | head -30", t=240,
       env={"WINEPREFIX": f"{W}/pfx", "WINEDEBUG": "+loaddll"})
print("[done] fsr-optihow", flush=True)
time.sleep(10)
