import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print(run("tail -n 12 ~/stage2-seed/build_resume1.log; echo ---ERRCOUNT---; grep -c 'Error' ~/stage2-seed/build_resume1.log; grep -n 'error:' ~/stage2-seed/build_resume1.log | head -n 10"), flush=True)
print(run("tail -n 6 ~/stage2-seed/build_install1.log 2>/dev/null; ls -la ~/hipblaslt-gfx1010-install/lib/ | head -n 25; ls ~/hipblaslt-gfx1010-install/lib/hipblaslt/library/gfx1010/ | head -n 30"), flush=True)
print("HB re-make check", flush=True)
print(run("cd ~/hipblaslt-1010-build && timeout 800 make -j12 2>&1 | tail -n 15; echo done"), flush=True)
print("DONE_STAGE2_JOBZ", flush=True)
