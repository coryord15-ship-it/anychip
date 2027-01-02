import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job57.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== probe_out.txt head (device + ID_A cases) ===")
emit(run("head -30 ~/stage9-proof/probe_out.txt"))
EDIT = r'''
import os
p = os.path.expanduser('~/stage9-proof/proof-seed5/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml')
src = open(p).read()
print("SourceSwap: true count:", src.count("SourceSwap: true"))
src = src.replace("SourceSwap: true", "SourceSwap: false")
d = os.path.expanduser('~/stage9-proof/proof-seed6')
os.makedirs(d, exist_ok=True)
open(os.path.join(d, 'gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml'), 'w').write(src)
print("control seed6 written")
'''
open(os.path.expanduser('~/stage9-proof/edit_seed7.py'),'w').write(EDIT)
emit(run("/usr/bin/python3 ~/stage9-proof/edit_seed7.py"))
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
emit("=== create-library control seed6 (SourceSwap false) ===")
emit(run("rm -rf ~/stage9-proof/lib-proof6 && cd ~/hipblaslt-1010-build/device-library && timeout 2700 " + ENV + " -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage9-proof/proof-seed6 ~/stage9-proof/lib-proof6 HIP > ~/stage9-proof/createlib-proof6.log 2>&1; echo EXIT=$?; find ~/stage9-proof/lib-proof6/library -type f 2>/dev/null | wc -l", timeout=2900))
emit("=== stage install-proof6 + compile + run control probe ===")
emit(run("rm -rf ~/stage9-proof/install-proof6 && cp -r ~/hipblaslt-gfx1010-install ~/stage9-proof/install-proof6 && cd ~/stage9-proof/install-proof6/lib/hipblaslt/library/gfx1010 && for f in TensileLibrary_lazy_gfx1010.dat.zlib TensileLiteLibrary_lazy_gfx1010_Mapping.dat.zlib TensileLiteLibrary_lazy_gfx1010_UidMapping.dat.zlib Kernels.so-000-gfx1010.hsaco TensileLibrary_HH_SH_HA_Bias_SAV_UA_Type_HS_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat.zlib TensileLibrary_HH_SH_HA_Bias_SAV_UA_Type_HS_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.co; do cp ~/stage9-proof/lib-proof6/library/gfx1010/$f .; done && echo STAGED"))
emit(run("INST=$HOME/stage9-proof/install-proof6; /opt/rocm-7.2.4/bin/hipcc -O2 -I$INST/include ~/stage9-proof/probe_fp16.cpp -o ~/stage9-proof/probe_fp16_ctl -L$INST/lib -lhipblaslt -Wl,-rpath,$INST/lib > ~/stage9-proof/compile6.log 2>&1; echo COMPILE_EXIT=$?; cd ~/stage9-proof && timeout 1500 ./probe_fp16_ctl > ~/stage9-proof/probe_out6.txt 2>&1; echo PROBE_EXIT=$?; grep -E 'DEVICE|CASE|PROBE_FAILS' ~/stage9-proof/probe_out6.txt", timeout=1700))
print("DONE_STAGE9_JOB57", flush=True)
