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
LOGF = os.path.expanduser('~/stage3/jobh_fp16b.txt')
def emit(s):
    with open(LOGF,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== field diff HSS sol0 vs DD sol0 (diagnostic) ===")
diff = '''
import yaml, os
h = yaml.safe_load(open(os.path.expanduser("~/stage3-fp16/attempt1/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml")))
d = yaml.safe_load(open(os.path.expanduser("~/hipblaslt-seed-db/gfx1010_DB_seed.yaml")))
hs, ds = h[5][0], d[5][0]
keys = sorted(set(hs) | set(ds))
for k in keys:
    hv, dv = hs.get(k, "<ABSENT>"), ds.get(k, "<ABSENT>")
    if hv != dv:
        print("DIFF", k, "| HSS:", hv, "| DD:", dv)
print("LdsBlockSizePerPad HSS sols:", [s.get("LdsBlockSizePerPad") for s in h[5]], "DD sols:", [s.get("LdsBlockSizePerPad") for s in d[5]])
'''
emit(run("python3 - <<'PYEOF'\n" + diff + "PYEOF"))
emit("=== build attempt2: LdsBlockSizePerPad <- DD value ===")
build = '''
import yaml, os
src = os.path.expanduser("~/stage3-fp16/attempt1/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml")
d = yaml.safe_load(open(src))
dd = yaml.safe_load(open(os.path.expanduser("~/hipblaslt-seed-db/gfx1010_DB_seed.yaml")))
for i, sol in enumerate(d[5]):
    donor = dd[5][i % len(dd[5])]
    if "LdsBlockSizePerPad" in donor:
        sol["LdsBlockSizePerPad"] = donor["LdsBlockSizePerPad"]
    else:
        sol.pop("LdsBlockSizePerPad", None)
    print("sol", i, "LdsBlockSizePerPad ->", sol.get("LdsBlockSizePerPad", "<ABSENT>"))
outdir = os.path.expanduser("~/stage3-fp16/attempt2"); os.makedirs(outdir, exist_ok=True)
txt = yaml.safe_dump(d, default_flow_style=False, sort_keys=False, width=1000000)
import re
txt = re.sub(r"- - Device 731f", "- [Device 731f]", txt)
open(os.path.join(outdir, "gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml"), "w").write(txt)
print("attempt2 written")
'''
emit(run("python3 - <<'PYEOF'\n" + build + "PYEOF"))
emit("=== attempt2: validate ===")
emit(run(f"{ENV} -m tensilelite logic ~/stage3-fp16/attempt2 --architecture gfx1010 --use-bundled-known-bugs --check-all 2>&1 | tail -n 4", timeout=900))
emit("=== attempt2: create-library ===")
emit(run(f"{ENV} -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage3-fp16/attempt2 ~/stage3-fp16/attempt2-out HIP > ~/stage3-fp16/attempt2.log 2>&1; tail -n 4 ~/stage3-fp16/attempt2.log; grep -n 'reject' ~/stage3-fp16/attempt2.log | head -n 5; find ~/stage3-fp16/attempt2-out -type f 2>/dev/null | head", timeout=1800))
print("DONE_STAGE3_JOBH", flush=True)
