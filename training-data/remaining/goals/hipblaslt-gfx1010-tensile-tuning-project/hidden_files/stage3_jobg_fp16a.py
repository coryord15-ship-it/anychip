import subprocess, os, shutil
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=1800):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
BASE = os.path.expanduser('~/stage3-fp16')
os.makedirs(BASE, exist_ok=True)
LOGF = os.path.expanduser('~/stage3/jobg_fp16a.txt')
def emit(s):
    with open(LOGF,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
SEED = os.path.expanduser('~/hipblaslt-gfx1010-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml')

emit("=== attempt0: reproduce known rejection ===")
a0 = os.path.join(BASE,'attempt0'); os.makedirs(a0, exist_ok=True)
shutil.copy(SEED, os.path.join(a0, os.path.basename(SEED)))
out0 = os.path.join(BASE,'attempt0-out')
emit(run(f"{ENV} -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments {a0} {out0} HIP 2>&1 | tail -n 6", timeout=1800))

emit("=== build attempt1: DD-fixture geometry transplant ===")
build = '''
import yaml, os
src = os.path.expanduser("~/stage3-fp16/attempt0/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml")
raw = open(src).read().splitlines()
header_lines = raw[:4]
print("orig header lines:", header_lines)
d = yaml.safe_load(open(src))
dd = yaml.safe_load(open(os.path.expanduser("~/hipblaslt-seed-db/gfx1010_DB_seed.yaml")))
FIELDS = ["MacroTile0","MacroTile1","WorkGroup","ThreadTile","DepthU","GlobalReadVectorWidthA","GlobalReadVectorWidthB","LocalReadVectorWidth","VectorWidthA","VectorWidthB","PrefetchGlobalRead","PrefetchLocalRead","WorkGroupMapping","NumThreads","WavefrontSize","GlobalSplitU","ScheduleIterAlg"]
sols = d[5]; dsols = dd[5]
for i, sol in enumerate(sols):
    donor = dsols[i % len(dsols)]
    for f in FIELDS:
        if f in donor:
            sol[f] = donor[f]
    print("sol", i, "geometry now:", dict((f, sol.get(f)) for f in FIELDS))
outdir = os.path.expanduser("~/stage3-fp16/attempt1"); os.makedirs(outdir, exist_ok=True)
body = yaml.safe_dump(d, default_flow_style=False, sort_keys=False, width=1000000)
lines = body.splitlines()
# restore the exact original header lines: the doc list starts with the version dict;
# find the line index of the 4th top-level item start in dumped output is fragile,
# instead rebuild: original file header occupies lines until the first "- Activation" style key of section[1]?
# Simpler robust approach: keep dumped body, but patch the three arch/device lines textually:
import re
txt = "\\n".join(lines) + "\\n"
txt = txt.replace("- gfx1100", "- gfx1010").replace("- navi31", "- gfx1010")
# device line forms: ensure a line exactly "- [Device 731f]" exists in flow form
txt = re.sub(r"- - Device 731f", "- [Device 731f]", txt)
txt = re.sub(r"- \\[Device 73f0\\]", "- [Device 731f]", txt)
open(os.path.join(outdir, "gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml"), "w").write(txt)
print("attempt1 written")
print("\\n".join(open(os.path.join(outdir, "gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml")).read().splitlines()[:6]))
'''
emit(run("python3 - <<'PYEOF'\n" + build + "PYEOF"))
emit("=== attempt1: validate (logic --check-all) ===")
a1 = os.path.join(BASE,'attempt1')
emit(run(f"{ENV} -m tensilelite logic {a1} --architecture gfx1010 --use-bundled-known-bugs --check-all 2>&1 | tail -n 6", timeout=900))
emit("=== attempt1: create-library ===")
out1 = os.path.join(BASE,'attempt1-out')
emit(run(f"{ENV} -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments {a1} {out1} HIP 2>&1 | tail -n 10", timeout=1800))
emit(run(f"find {out1} -type f 2>/dev/null | head -n 20"))
print("DONE_STAGE3_JOBG", flush=True)
