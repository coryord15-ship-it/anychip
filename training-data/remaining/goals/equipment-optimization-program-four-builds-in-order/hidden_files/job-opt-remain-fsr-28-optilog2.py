import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
LOG="~/fsr-work/run-optiB/OptiScaler.log"
sec("LOG LINES 155-200 (create path)")
print(run(f"sed -n '155,200p' {LOG}"))
sec("LOG: feature/fallback/error greps")
print(run(f"grep -anE 'Feature|fallback|Fallback|failed|Failed|error|Error|Fsr31|FSR31|Fsr4|FSR4|model|Model' {LOG} | grep -avE 'Hook|hkIsSupported|ini|InitFSR4' | head -30"))
print("[done] fsr-optilog2", flush=True)
import time; time.sleep(10)
