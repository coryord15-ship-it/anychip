import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job49.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit(run("/usr/bin/python3 - <<'PYEOF'\nimport os\np = os.path.expanduser('~/stage9-proof/seed-sol2/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml')\nt = open(p).read()\nold = '  - 1LDSBuffer: 0'\nassert t.count(old) == 1, t.count(old)\nt = t.replace(old, '- - 1LDSBuffer: 0', 1)\nopen(p,'w').write(t)\nprint('fixed first solution line')\nPYEOF"))
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
emit("=== create-library seed-sol2 (fixed) ===")
emit(run("rm -rf ~/stage9-proof/lib-sol2 && cd ~/hipblaslt-1010-build/device-library && timeout 2700 " + ENV + " -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage9-proof/seed-sol2 ~/stage9-proof/lib-sol2 HIP > ~/stage9-proof/createlib-sol2.log 2>&1; echo EXIT=$?; grep -cE 'error 3|FATAL' ~/stage9-proof/createlib-sol2.log; find ~/stage9-proof/lib-sol2/library -type f 2>/dev/null; ls ~/stage9-proof/lib-sol2/build_tmp/*/assembly/*.o 2>/dev/null | wc -l; tail -3 ~/stage9-proof/createlib-sol2.log | cut -c1-200", timeout=2900))
print("DONE_STAGE9_JOB49", flush=True)
