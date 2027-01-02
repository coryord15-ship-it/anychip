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

print("HB stage6 derive start", flush=True)
res = run("rm -rf ~/stage6-fp16-seed-nongsu ~/stage6-fp16-out-nongsu && cp -r ~/stage5-fp16-seed ~/stage6-fp16-seed-nongsu && "
          "sed -i 's/^    GlobalSplitU: 1$/    GlobalSplitU: 0/' ~/stage6-fp16-seed-nongsu/*.yaml && "
          "echo '--- diff vs stage5 (GSU) seed ---' && diff ~/stage5-fp16-seed/*.yaml ~/stage6-fp16-seed-nongsu/*.yaml; "
          "echo '--- SplitU lines in variant ---' && grep -n 'SplitU' ~/stage6-fp16-seed-nongsu/*.yaml")
print(res[-4000:], flush=True)
open(os.path.expanduser('~/stage6_derive_result.txt'),'w').write(res)

print("HB stage6 validating variant", flush=True)
res = run(f"cd ~/hipblaslt-1010-build/device-library && timeout 600 {ENV} -m tensilelite logic ~/stage6-fp16-seed-nongsu --architecture gfx1010 --use-bundled-known-bugs --check-all > ~/stage6_validate.log 2>&1; echo EXIT=$?; tail -n 30 ~/stage6_validate.log")
print(res[-4000:], flush=True)
open(os.path.expanduser('~/stage6_validate_result.txt'),'w').write(res)

if "Reject 0" in res and "Keep 3" in res:
    print("HB stage6 validation Keep 3/3 Reject 0 - proceeding to emit", flush=True)
    print("HB stage6 create-library start", flush=True)
    res = run(f"cd ~/hipblaslt-1010-build/device-library && timeout 2800 {ENV} -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ ~/stage6-fp16-seed-nongsu ~/stage6-fp16-out-nongsu HIP > ~/stage6_emit.log 2>&1; echo EXIT=$?; tail -n 30 ~/stage6_emit.log; echo '--- out tree ---'; find ~/stage6-fp16-out-nongsu -type f | head -n 40; du -sh ~/stage6-fp16-out-nongsu 2>/dev/null")
    print(res[-6000:], flush=True)
    open(os.path.expanduser('~/stage6_emit_result.txt'),'w').write(res)
else:
    print("HB stage6 validation did NOT pass clean - emit SKIPPED per brief", flush=True)
    open(os.path.expanduser('~/stage6_emit_result.txt'),'w').write("EMIT SKIPPED: validation did not return Keep 3 / Reject 0\n" + res)
print("DONE_STAGE6_JOB4", flush=True)
