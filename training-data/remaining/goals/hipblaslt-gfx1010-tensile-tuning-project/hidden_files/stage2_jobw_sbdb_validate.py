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
log=[]
for name in ['sb','db']:
    d=f'~/hipblaslt-seed-{name}'
    print(f"HB validate {name}", flush=True)
    val = run(f"cd ~/hipblaslt-1010-build/device-library && {ENV} -m tensilelite logic {d} --architecture gfx1010 --use-bundled-known-bugs --check-all 2>&1 | tail -n 8")
    print(name.upper(), 'VAL:', val[-500:], flush=True)
    log.append(f"=== {name} VAL ===\n{val}")
    print(f"HB createlib {name}", flush=True)
    res = run(f"cd ~/hipblaslt-1010-build/device-library && timeout 2400 {ENV} -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments {d} {d}-out HIP 2>&1 | tail -n 35; echo ---OUTDIR---; find {d}-out -type f 2>/dev/null | head -n 30; du -sh {d}-out 2>/dev/null")
    print(name.upper(), 'CREATELIB tail:', res[-3000:], flush=True)
    log.append(f"=== {name} CREATELIB ===\n{res}")
open(os.path.expanduser('~/stage2-seed/jobw_sbdb_validate.txt'),'w').write("\n".join(log))
print("DONE_STAGE2_JOBW", flush=True)
