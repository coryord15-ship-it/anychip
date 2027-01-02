import subprocess, time
BD = "~/src/llvm-staging-build"
INS = "~/llvm-staging-install"
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout+p.stderr).strip()
    except Exception as e:
        return -1, f"ERR {e}"
# 1) install with heartbeat
proc = subprocess.Popen(f"cd {BD} && nohup ninja install > {BD}/install.log 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True)
pid = proc.communicate()[0].strip()
t0 = time.time()
while time.time() - t0 < 1500:
    rc, alive = run(f"kill -0 {pid} 2>/dev/null && echo yes || echo no")
    print("INSTALL_TICK " + run(f"tail -1 {BD}/install.log")[1][:90], flush=True)
    if alive == "no": break
    time.sleep(45)
rc, chk = run(f"ls {INS}/bin/clang {INS}/bin/llc 2>&1; tail -2 {BD}/install.log")
print("INSTALL_CHECK:\n" + chk[:300], flush=True)
# 2) device-libs configure + build
DB = "~/src/device-libs-build"
rc, out = run(f"~/tools/cmake-3.31.6-linux-x86_64/bin/cmake -S ~/src/llvm-project-staging/amd/device-libs -B {DB} -DCMAKE_PREFIX_PATH={INS} -DCMAKE_INSTALL_PREFIX=~/rocdevlib-staging-install > {DB}-cfg.log 2>&1; echo RC=$?; tail -4 {DB}-cfg.log", timeout=600)
print("DEVLIB_CFG: " + out[-450:], flush=True)
proc = subprocess.Popen(f"cd {DB} && nohup ninja install > {DB}/build.log 2>&1 & echo $!", shell=True, stdout=subprocess.PIPE, text=True)
pid = proc.communicate()[0].strip()
t0 = time.time()
while time.time() - t0 < 2400:
    rc, alive = run(f"kill -0 {pid} 2>/dev/null && echo yes || echo no")
    print("DEVLIB_TICK " + run(f"tail -1 {DB}/build.log")[1][:90], flush=True)
    if alive == "no": break
    time.sleep(45)
rc, bc = run("find ~/rocdevlib-staging-install -name '*1310*' -o -name '*131*' | head -8; echo ---; find ~/rocdevlib-staging-install -name '*.bc' | head -6; echo ---; tail -2 " + DB + "/build.log")
print("DEVLIB_RESULT:\n" + bc[:700], flush=True)
print("DONE_DEVLIBS", flush=True)
