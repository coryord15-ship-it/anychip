import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(t, txt):
    out.append(f"===== {t} ====="); out.append(txt); print("HB", t, flush=True)
TL="~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
add("valid_chip_id.py", run(f"cat {TL}/logic/valid_chip_id.py"))
add("headers of assorted shipped files", run("for f in $(find ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full -name '*.yaml' | head -n 6); do echo FILE=$f; head -n 1 $f; done"))
add("gfx1010 chip ids anywhere", run("grep -rn '731f\\|731F' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/ 2>/dev/null | head -n 20"))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/jobh_chipid.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE2_JOBH", flush=True)
