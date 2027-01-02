import subprocess
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print(run("cd ~/stage3/probe && /opt/rocm-7.2.4/bin/hipcc -O2 -I$HOME/hipblaslt-gfx1010-install/include probe.cpp -o probe -L$HOME/hipblaslt-gfx1010-install/lib -lhipblaslt -Wl,-rpath,$HOME/hipblaslt-gfx1010-install/lib:/opt/rocm-7.2.4/lib 2>&1 | grep -A4 'error' | head -n 40; ls -la probe 2>/dev/null"), flush=True)
print("DONE_STAGE3_JOBD4", flush=True)
