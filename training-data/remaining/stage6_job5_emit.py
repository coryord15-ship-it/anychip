import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
def run(cmd, timeout=2900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)

print("HB stage6 job5 re-verify validation log + seed, then emit", flush=True)
res = run("grep -A3 'Total' ~/stage6_validate.log | tail -n 6; grep -c 'GlobalSplitU: 0' ~/stage6-fp16-seed-nongsu/*.yaml; grep -c 'GlobalSplitU: 1' ~/stage6-fp16-seed-nongsu/*.yaml || true")
print(res[-2000:], flush=True)
print("HB stage6 create-library start", flush=True)
res = run(f"cd ~/hipblaslt-1010-build/device-library && timeout 2800 {ENV} -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ ~/stage6-fp16-seed-nongsu ~/stage6-fp16-out-nongsu HIP > ~/stage6_emit.log 2>&1; echo EXIT=$?; tail -n 30 ~/stage6_emit.log; echo '--- out tree ---'; find ~/stage6-fp16-out-nongsu -type f | head -n 40; du -sh ~/stage6-fp16-out-nongsu 2>/dev/null")
print(res[-6500:], flush=True)
open(os.path.expanduser('~/stage6_emit_result.txt'),'w').write(res)
print("DONE_STAGE6_JOB5", flush=True)
