import subprocess, os
def run(c,t=60):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t)
    return (r.stdout+r.stderr).strip()
print(run("mkdir -p ~/fsr-work ~/src && echo ok"))
# detached: FidelityFX SDK shallow clone at v2.4.0
print(run("cd ~/src && if [ -d FidelityFX-SDK ]; then echo SDK_DIR_EXISTS; else nohup git clone --depth 1 --branch v2.4.0 https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git FidelityFX-SDK > ~/fsr-work/ffx-clone.log 2>&1 & echo CLONE_PID $!; fi"))
# detached: OptiScaler 0.9.5 release archive
print(run("cd ~/fsr-work && if [ -f Optiscaler_0.9.5.7z ]; then echo ARCHIVE_EXISTS; else nohup curl -sL -o Optiscaler_0.9.5.7z https://github.com/optiscaler/OptiScaler/releases/download/v0.9.5/Optiscaler_0.9.5-final.20261116.7z > ~/fsr-work/opti-dl.log 2>&1 & echo CURL_PID $!; fi"))
print(run("sleep 5; ps aux | grep -E 'git clone|curl -sL' | grep -v grep | awk '{print $2, $11, $12, $13}'; ls -la ~/fsr-work/"))
print("[done] fsr-acquire-launch (transfers detached; poll next)", flush=True)
import time; time.sleep(10)
