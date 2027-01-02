import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
O="~/fsr-work/optiscaler-0.9.5"
sec("INI LINES 1-18 RAW ([Upscalers] section)")
print(run(f"sed -n '1,18p' {O}/OptiScaler.ini | cat -A | cut -c1-160"))
sec("INI LINES 488-520 RAW ([FSR] section head)")
print(run(f"sed -n '488,520p' {O}/OptiScaler.ini | cut -c1-160"))
print("[done] fsr-inikeys", flush=True)
import time; time.sleep(10)
