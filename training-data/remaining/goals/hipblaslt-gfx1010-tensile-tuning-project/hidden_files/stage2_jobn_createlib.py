import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print("HB createlib start", flush=True)
res = run(f"cd ~/hipblaslt-1010-build/device-library && timeout 2800 {ENV} -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/hipblaslt-gfx1010-seed ~/hipblaslt-gfx1010-seed-out HIP 2>&1 | tail -n 80; ls -laR ~/hipblaslt-gfx1010-seed-out 2>/dev/null | head -n 80; du -sh ~/hipblaslt-gfx1010-seed-out 2>/dev/null")
open(os.path.expanduser('~/stage2-seed/jobn_createlib.txt'),'w').write(res)
print(res[-7000:])
print("DONE_STAGE2_JOBN", flush=True)
