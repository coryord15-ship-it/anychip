import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
os.makedirs(os.path.expanduser('~/stage9-proof'), exist_ok=True)
LOG = os.path.expanduser('~/stage9_recon/job23.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== seed ProblemType / ProblemSizes ===")
emit(run("sed -n '1,120p' ~/stage7-fp16-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml | grep -n 'DataType\\|Activation\\|Bias\\|TransA\\|TransB\\|ProblemSizes\\|Range\\|Exact\\|Index' | head -40"))
emit(run("grep -n 'ProblemSizes' -A 12 ~/stage7-fp16-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml | head -30"))
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
emit("=== create-library attempt4 seed (with VALUSwap component) ===")
emit(run("rm -rf ~/stage9-proof/lib-out && cd ~/hipblaslt-1010-build/device-library && timeout 2700 " + ENV + " -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage7-fp16-seed ~/stage9-proof/lib-out HIP > ~/stage9-proof/createlib.log 2>&1; echo EXIT=$?; tail -n 25 ~/stage9-proof/createlib.log", timeout=2900))
emit("=== output tree ===")
emit(run("find ~/stage9-proof/lib-out -type f | head -40; du -sh ~/stage9-proof/lib-out 2>/dev/null"))
print("DONE_STAGE9_JOB23", flush=True)
