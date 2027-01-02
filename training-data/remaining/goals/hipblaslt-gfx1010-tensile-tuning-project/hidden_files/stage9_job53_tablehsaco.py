import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job53.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== table items 6 and 7 ===")
emit(run("/usr/bin/python3 - <<'PYEOF'\nimport yaml, os, json\np = os.path.expanduser('~/stage9-proof/proof-seed5/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml')\ndata = yaml.safe_load(open(p))\nprint('item6:', json.dumps(data[6])[:400])\nfor e in data[7]:\n    print('entry:', json.dumps(e)[:220])\nPYEOF"))
emit("=== kernels inside proof hsaco ===")
emit(run("strings ~/stage9-proof/lib-proof5/library/gfx1010/Kernels.so-000-gfx1010.hsaco | grep -oE 'Cijk_Alik_Bljk_HSS_BH_Bias_HA_S_SAV_UserArgs_MT[0-9]+x[0-9]+x[0-9]+' | sort -u"))
emit("=== stage install-proof ===")
emit(run("rm -rf ~/stage9-proof/install-proof && cp -r ~/hipblaslt-gfx1010-install ~/stage9-proof/install-proof && cd ~/stage9-proof/install-proof/lib/hipblaslt/library/gfx1010 && cp ~/stage9-proof/lib-proof5/library/gfx1010/TensileLibrary_lazy_gfx1010.dat.zlib . && cp ~/stage9-proof/lib-proof5/library/gfx1010/TensileLiteLibrary_lazy_gfx1010_Mapping.dat.zlib . && cp ~/stage9-proof/lib-proof5/library/gfx1010/TensileLiteLibrary_lazy_gfx1010_UidMapping.dat.zlib . && cp ~/stage9-proof/lib-proof5/library/gfx1010/Kernels.so-000-gfx1010.hsaco . && cp ~/stage9-proof/lib-proof5/library/gfx1010/TensileLibrary_HH_SH_HA_Bias_SAV_UA_Type_HS_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.dat.zlib . && cp ~/stage9-proof/lib-proof5/library/gfx1010/TensileLibrary_HH_SH_HA_Bias_SAV_UA_Type_HS_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_gfx1010.co . && ls"))
print("DONE_STAGE9_JOB53", flush=True)
