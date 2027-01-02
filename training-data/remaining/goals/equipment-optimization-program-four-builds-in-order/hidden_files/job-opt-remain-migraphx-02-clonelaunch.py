import subprocess, time
def run(c,timeout=180):
    r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=timeout); return (r.stdout+r.stderr).strip()
print(run("curl -s http://127.0.0.1:8799/watch -o /tmp/w.html; echo MIGRAPHX_COUNT=$(grep -c MIGRAPHX /tmp/w.html); echo SHMEMLAT_COUNT=$(grep -c 'SHMEM LATENCY' /tmp/w.html); curl -s http://127.0.0.1:8799/opt/migraphx | head -c 300; echo; tail -3 ~/joe-link/restart-waiter.log"))
print("=== refs ===")
print(run("git ls-remote https://github.com/ROCm/AMDMIGraphX.git 'refs/heads/release/rocm-rel-7.2' 'refs/heads/rocm-7.2*' 'refs/tags/rocm-7.2*' 2>&1 | head -20",timeout=240))
LAUNCH=r'''
import subprocess, os
log=open("~/migraphx-clone.log","w")
script = (
 "cd ~/src && "
 "REF=''; "
 "if git ls-remote https://github.com/ROCm/AMDMIGraphX.git refs/heads/release/rocm-rel-7.2 | grep -q .; then REF=release/rocm-rel-7.2; KIND=branch; "
 "else REF=rocm-7.2.2; KIND=tag; fi; "
 "echo \"CHOSEN_REF=$REF KIND=$KIND\"; "
 "if [ \"$KIND\" = branch ]; then git clone --depth 1 -b \"$REF\" https://github.com/ROCm/AMDMIGraphX.git AMDMIGraphX; "
 "else git clone --depth 1 --branch \"$REF\" https://github.com/ROCm/AMDMIGraphX.git AMDMIGraphX; fi; "
 "echo CLONE_RC=$?; cd AMDMIGraphX && git log -1 --format='HEAD %H %cs %s' && du -sh . "
)
subprocess.Popen(["/usr/bin/nohup","bash","-c",script],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,cwd="~/src")
print("CLONE_LAUNCHED detached -> ~/migraphx-clone.log")
'''
open("/tmp/launch.py","w").write(LAUNCH)
print(run("python3 /tmp/launch.py; sleep 3; cat ~/migraphx-clone.log"))
print("[done] clonelaunch")
print("HOLD",flush=True); time.sleep(15)
