import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job59.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== stage3 probe main (usage) ===")
emit(run("sed -n '95,150p' ~/stage3/probe/probe.cpp"))
emit(run("mkdir -p ~/stage9-proof/seed-ss && cp ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1010/GridBased/gfx1010_Cijk_Ailk_Bjlk_SS_seed.yaml ~/stage9-proof/seed-ss/ && ls ~/stage9-proof/seed-ss/"))
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
emit("=== create-library SS seed (standalone) ===")
emit(run("rm -rf ~/stage9-proof/lib-ss && cd ~/hipblaslt-1010-build/device-library && timeout 2700 " + ENV + " -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage9-proof/seed-ss ~/stage9-proof/lib-ss HIP > ~/stage9-proof/createlib-ss.log 2>&1; echo EXIT=$?; find ~/stage9-proof/lib-ss/library -type f 2>/dev/null", timeout=2900))
emit("=== stage install-ss + build stage3 probe against it + run ===")
emit(run("rm -rf ~/stage9-proof/install-ss && cp -r ~/hipblaslt-gfx1010-install ~/stage9-proof/install-ss && cd ~/stage9-proof/install-ss/lib/hipblaslt/library/gfx1010 && for f in TensileLibrary_lazy_gfx1010.dat.zlib TensileLiteLibrary_lazy_gfx1010_Mapping.dat.zlib TensileLiteLibrary_lazy_gfx1010_UidMapping.dat.zlib Kernels.so-000-gfx1010.hsaco TensileLibrary_SS_SS_HA_Bias_SAV_UA_Type_SS_Contraction_l_Ailk_Bjlk_Cijk_Dijk_gfx1010.dat.zlib TensileLibrary_SS_SS_HA_Bias_SAV_UA_Type_SS_Contraction_l_Ailk_Bjlk_Cijk_Dijk_gfx1010.co; do cp ~/stage9-proof/lib-ss/library/gfx1010/$f . 2>/dev/null || echo MISSING $f; done; echo STAGED_SS"))
emit(run("INST=$HOME/stage9-proof/install-ss; /opt/rocm-7.2.4/bin/hipcc -O2 -I$INST/include ~/stage3/probe/probe.cpp -o ~/stage9-proof/probe_ss_ctl -L$INST/lib -lhipblaslt -Wl,-rpath,$INST/lib > ~/stage9-proof/compile_ss.log 2>&1; echo COMPILE_EXIT=$?; grep -E 'error' ~/stage9-proof/compile_ss.log | head -3", timeout=900))
print("DONE_STAGE9_JOB59", flush=True)
