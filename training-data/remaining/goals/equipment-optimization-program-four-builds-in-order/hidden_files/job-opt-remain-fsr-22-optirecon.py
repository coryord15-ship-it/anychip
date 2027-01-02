import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
O="~/fsr-work/optiscaler-0.9.5"
sec("OPTI DIR")
print(run(f"ls -la {O}"))
sec("INI: FSR4 / WATERMARK / LOG / FFX KEYS (with line numbers)")
print(run(f"grep -n -iE 'fsr4|watermark|log|ffx|int8' {O}/OptiScaler.ini | head -60"))
sec("INI: SECTION HEADERS")
print(run(f"grep -n '^\\[' {O}/OptiScaler.ini"))
print("[done] fsr-optirecon", flush=True)
import time; time.sleep(10)
