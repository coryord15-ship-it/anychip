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
SEED="~/hipblaslt-gfx1010-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml"
edit = run(f"python3 -c \"t=open('{SEED}').read(); n=t.count('LocalReadVectorWidth: 16'); print('replacing', n); assert n==3; open('{SEED}','w').write(t.replace('LocalReadVectorWidth: 16','LocalReadVectorWidth: 1'))\"")
print(edit, flush=True)
print("HB validate v4", flush=True)
val = run(f"cd ~/hipblaslt-1010-build/device-library && {ENV} -m tensilelite logic ~/hipblaslt-gfx1010-seed --architecture gfx1010 --use-bundled-known-bugs --check-all 2>&1 | tail -n 6")
print(val, flush=True)
print("HB createlib v4", flush=True)
res = run(f"cd ~/hipblaslt-1010-build/device-library && timeout 2800 {ENV} -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/hipblaslt-gfx1010-seed ~/hipblaslt-gfx1010-seed-out HIP 2>&1 | tail -n 50; echo ---OUTDIR---; ls -laR ~/hipblaslt-gfx1010-seed-out 2>/dev/null | head -n 60; du -sh ~/hipblaslt-gfx1010-seed-out 2>/dev/null")
open(os.path.expanduser('~/stage2-seed/jobs_seed_v4.txt'),'w').write(edit + "\nVAL:\n" + val + "\nCREATELIB:\n" + res)
print(res[-6500:])
print("DONE_STAGE2_JOBS", flush=True)
