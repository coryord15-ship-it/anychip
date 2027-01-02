import subprocess
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
        return (r.stdout+r.stderr).strip()
    except subprocess.TimeoutExpired:
        return f"TIMEOUT after {t}s: {c[:80]}"
def sec(t): print(f"\n===== {t} =====", flush=True)
W="~/fsr-work"; SB="~/src/FidelityFX-SDK/Kits/FidelityFX/signedbin"
sec("POWER 5700 ON")
print(run("for f in /sys/bus/pci/devices/0000:07:00.0/power/control /sys/bus/pci/devices/0000:07:00.1/power/control; do echo on | sudo -n tee $f >/dev/null; echo $f=$(cat $f); done"))
sec("RUN DIR SETUP")
print(run(f"ls {SB}; rm -rf {W}/run-stock && mkdir -p {W}/run-stock && cp {W}/host/fsrhost.exe {W}/run-stock/ && cp {SB}/*.dll {W}/run-stock/ && ls -la {W}/run-stock/"))
sec("NET BEFORE")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -20; echo NET_BEFORE_DONE"))
sec("WINE BASELINE RUN (stock AMD DLLs, auto version)")
print(run(f"cd {W}/run-stock && WINEPREFIX={W}/pfx WINEDEBUG=-all DISPLAY= timeout 900 {W}/proton-ge/files/bin/wine fsrhost.exe 'Z:\\home\\cory\\fsr-work\\run-stock\\amd_fidelityfx_loader_vk.dll' stock auto 'Z:\\home\\cory\\fsr-work\\run-stock\\stock.bmp' 2>&1 | tail -c 5000; echo WINE_PIPE_DONE", t=960))
sec("NET AFTER")
print(run("ss -tn state established | awk 'NR>1 {print $5}' | grep -vE '127\\.0\\.0\\.1|::1' | sort -u | head -20; echo NET_AFTER_DONE"))
sec("RUN DIR AFTER")
print(run(f"ls -la {W}/run-stock/"))
print("[done] fsr-baseline", flush=True)
import time; time.sleep(10)
