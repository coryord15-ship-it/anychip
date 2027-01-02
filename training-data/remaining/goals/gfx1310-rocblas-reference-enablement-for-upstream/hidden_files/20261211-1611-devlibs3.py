import subprocess, time
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
INS = "~/llvm-staging-install"
DB = "~/src/device-libs-build"
run(f"rm -rf {DB}", timeout=120)
rc, out = run(f"~/tools/cmake-3.31.6-linux-x86_64/bin/cmake -S ~/src/llvm-project-staging/amd/device-libs -B {DB} -G Ninja -DCMAKE_PREFIX_PATH={INS} -DCMAKE_INSTALL_PREFIX=~/rocdevlib-staging-install > ~/src/devlib-cfg3.log 2>&1; echo RC=$?; tail -2 ~/src/devlib-cfg3.log", timeout=600)
print("DEVLIB_CFG3: " + out[-250:], flush=True)
proc = subprocess.Popen(f"cd {DB} && nohup ninja install > {DB}/build3.log 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True)
pid = proc.communicate()[0].strip()
t0 = time.time()
while time.time() - t0 < 3000:
    rc, alive = run(f"kill -0 {pid} 2>/dev/null && echo yes || echo no")
    print("DEVLIB_TICK " + run(f"tail -1 {DB}/build3.log")[1][:90], flush=True)
    if alive == "no": break
    time.sleep(45)
rc, bc = run("find ~/rocdevlib-staging-install \\( -name '*1310*' -o -name '*131*' \\) 2>/dev/null | head -8; echo ---SAMPLE---; find ~/rocdevlib-staging-install -name '*.bc' 2>/dev/null | head -5; echo ---TAIL---; tail -2 " + DB + "/build3.log")
print("DEVLIB_RESULT3:\n" + bc[:800], flush=True)
print("DONE_DEVLIBS3", flush=True)
