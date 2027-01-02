import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
builder = os.path.expanduser('~/stage2-seed/build_seed_v2.py')
NL = chr(10)
code = NL.join([
 "t=open('~/stage2-seed/template_gfx1103.yaml').read()",
 "lines=t.splitlines(keepends=True)",
 "assert lines[1].strip()=='- gfx1103', lines[1]",
 "assert lines[2].strip()=='- gfx1103', lines[2]",
 "assert lines[3].strip()=='- [Device 15c8]', lines[3]",
 "lines[1]='- gfx1010'+chr(10)",
 "lines[2]='- gfx1010'+chr(10)",
 "lines[3]='- [Device 731f]'+chr(10)",
 "t=''.join(lines)",
 "for old,new,want in [('EnableMatrixInstruction: true','EnableMatrixInstruction: false',3),('ISA: [11, 0, 3]','ISA: [10, 1, 0]',3),('MatrixInstruction: [16, 16, 16, 1]','MatrixInstruction: []',3)]:",
 "    n=t.count(old); print(old,'count',n); assert n==want,(old,n); t=t.replace(old,new)",
 "out='~/hipblaslt-gfx1010-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml'",
 "open(out,'w').write(t)",
 "import os; print('wrote',out,os.path.getsize(out))",
 "print('head:'); print(''.join(open(out).readlines()[:4]))",
])
open(builder,'w').write(code)
build = run(f"python3 {builder}")
print(build, flush=True)
val = run(f"cd ~/hipblaslt-1010-build/device-library && {ENV} -m tensilelite logic ~/hipblaslt-gfx1010-seed --architecture gfx1010 --use-bundled-known-bugs --check-all -v 2 2>&1 | grep -Ev '^[A-Za-z_0-9]+ +- +- ' | tail -n 60")
open(os.path.expanduser('~/stage2-seed/jobm_seed_v2_validation.txt'),'w').write(build + NL + "===== VALIDATION v2 =====" + NL + val)
print(val[-6500:])
print("DONE_STAGE2_JOBM", flush=True)
