import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(t, txt):
    out.append(f"===== {t} ====="); out.append(txt); print("HB", t, flush=True)
add("Architectures 940-1010", run("sed -n '940,1010p' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Common/Architectures.py"))
add("template head 8", run("head -n 8 ~/stage2-seed/template_gfx1103.yaml"))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/jobj_archinfo2.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE2_JOBJ", flush=True)
