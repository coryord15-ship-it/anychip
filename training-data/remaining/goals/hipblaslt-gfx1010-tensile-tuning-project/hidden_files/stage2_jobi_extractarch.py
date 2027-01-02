import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(t, txt):
    out.append(f"===== {t} ====="); out.append(txt); print("HB", t, flush=True)
add("_extractArchInfo", run("F=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Common/Architectures.py; L=$(grep -n 'def _extractArchInfo' $F | cut -d: -f1); echo LINE=$L; sed -n \"${L},$((L+90))p\" $F"))
add("GFX_CHIP_IDS gfx1010", run("grep -n 'GFX_CHIP_IDS' -A 40 ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Common/Architectures.py | head -n 60"))
add("seed file head", run("head -n 12 ~/hipblaslt-gfx1010-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml"))
add("template file head", run("head -n 3 ~/stage2-seed/template_gfx1103.yaml"))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/jobi_extractarch.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE2_JOBI", flush=True)
