import subprocess
def run(c):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=120); return (r.stdout+r.stderr).strip()
print(run("grep -E 'RESULT size=65536|VERIFY size=65536' ~/rocshmem-lat/bench1.log; echo ---CLOCKS-BEFORE---; grep -A3 'Card Series' ~/rocshmem-lat/bench1.log | head; grep -E 'sclk clock level|mclk clock level|Average Graphics|Temperature \\(Sensor edge\\)' ~/rocshmem-lat/bench1.log | head -20"))
print("[done] readback2")
import time; print("HOLD",flush=True); time.sleep(20)
