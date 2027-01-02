import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
def run(cmd, timeout=1200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print(run("grep -A6 '=== sb VAL ===' ~/stage2-seed/jobw_sbdb_validate.txt"), flush=True)
LOGIC="~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1010"
print(run(f"mkdir -p {LOGIC}/Equality {LOGIC}/GridBased && cp ~/hipblaslt-seed-db/gfx1010_DB_seed.yaml {LOGIC}/Equality/gfx1010_Cijk_Ailk_Bjlk_DD_seed.yaml && cp ~/hipblaslt-seed-sb/gfx1010_SB_seed.yaml {LOGIC}/GridBased/gfx1010_Cijk_Ailk_Bjlk_SS_seed.yaml && ls -laR {LOGIC}"), flush=True)
print(run("cd ~/src/rocm-libraries-1010lt && git status --porcelain -- projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1010 projects/hipblaslt/tensilelite/cmake cmake 2>/dev/null | head -n 20"), flush=True)
print("HB stamp against full library path", flush=True)
stamp = run(f"cd ~/hipblaslt-1010-build/device-library && {ENV} -m tensilelite logic ~/src/rocm-libraries-1010lt/projects/hipblaslt/library --architecture gfx1010 --use-bundled-known-bugs --check-all 2>&1 | tail -n 8")
print(stamp, flush=True)
open(os.path.expanduser('~/stage2-seed/jobx_install_seed.txt'),'w').write(stamp)
print("DONE_STAGE2_JOBX", flush=True)
