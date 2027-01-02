import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
os.makedirs(os.path.expanduser('~/stage2-seed'), exist_ok=True)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(t, txt):
    out.append(f"===== {t} ====="); out.append(txt); print("HB", t, flush=True)

add("create-library lines in build.make", run("grep -n 'create-library' ~/hipblaslt-1010-build/device-library/CMakeFiles/tensilelite-device-libraries.dir/build.make | cut -c1-3000"))
add("REPRODUCE WALL standalone", run(f"cd ~/hipblaslt-1010-build/device-library && {ENV} -m tensilelite logic ~/src/rocm-libraries-1010lt/projects/hipblaslt/library --architecture gfx1010 --use-bundled-known-bugs --check-all 2>&1 | tail -n 30; echo EXIT=${{PIPESTATUS[0]}}"))
TPL="~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1103/GridBased/gfx1103_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml"
run(f"cp {TPL} ~/stage2-seed/template_gfx1103.yaml; wc -c ~/stage2-seed/template_gfx1103.yaml")
add("template parsed structure", run("""python3 - <<'PYEOF'
import yaml
d=yaml.safe_load(open('~/stage2-seed/template_gfx1103.yaml'))
print(type(d), len(d))
for i,sec in enumerate(d):
    if isinstance(sec, dict):
        print(i, 'dict keys:', list(sec.keys())[:20])
        if 'ProblemType' in sec: print('  ProblemType:', sec['ProblemType'])
    elif isinstance(sec, list):
        print(i, 'list len', len(sec), 'first:', str(sec[0])[:400] if sec else None)
        for j,item in enumerate(sec):
            if isinstance(item, dict):
                print('   item', j, 'keys', len(item), 'name-ish:', {k:item[k] for k in list(item)[:6]})
    else:
        print(i, type(sec), str(sec)[:300])
PYEOF"""))
add("valid_matrix_instruction.py", run("cat ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/logic/valid_matrix_instruction.py"))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/jobd_wall_template.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE2_JOBD", flush=True)
