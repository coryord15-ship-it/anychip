import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=1800):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
LOGF = os.path.expanduser('~/stage3/jobh10_fp16e.txt')
def emit(s):
    with open(LOGF,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
build = '''
import yaml, os, re
src = os.path.expanduser("~/stage3-fp16/attempt4/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml")
d = yaml.safe_load(open(src))
for i, sol in enumerate(d[5]):
    print("sol", i, "UseDotInstruction", sol.get("UseDotInstruction"), "-> True")
    sol["UseDotInstruction"] = True
outdir = os.path.expanduser("~/stage3-fp16/attempt5"); os.makedirs(outdir, exist_ok=True)
txt = yaml.safe_dump(d, default_flow_style=False, sort_keys=False, width=1000000)
txt = re.sub(r"- - Device 731f", "- [Device 731f]", txt)
open(os.path.join(outdir, "gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml"), "w").write(txt)
print("attempt5 written")
'''
emit(run("python3 - <<'PYEOF'\n" + build + "PYEOF"))
emit("=== attempt5: validate ===")
emit(run(f"{ENV} -m tensilelite logic ~/stage3-fp16/attempt5 --architecture gfx1010 --use-bundled-known-bugs --check-all 2>&1 | tail -n 4", timeout=900))
emit("=== attempt5: create-library ===")
emit(run(f"{ENV} -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage3-fp16/attempt5 ~/stage3-fp16/attempt5-out HIP > ~/stage3-fp16/attempt5.log 2>&1; tail -n 5 ~/stage3-fp16/attempt5.log; grep -n 'reject\\|TypeError\\|Error' ~/stage3-fp16/attempt5.log | head -n 6; find ~/stage3-fp16/attempt5-out/library -type f 2>/dev/null | head", timeout=1800))
print("DONE_STAGE3_JOBH10", flush=True)
