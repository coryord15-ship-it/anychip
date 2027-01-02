import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
os.makedirs(os.path.expanduser('~/stage3'), exist_ok=True)
LOG = os.path.expanduser('~/stage3/joba_recon.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)

emit("=== rocm-smi VRAM used per GPU ===")
emit(run("/opt/rocm-7.2.4/bin/rocm-smi --showmeminfo vram 2>/dev/null | grep -E 'GPU\\[|Used' | head -n 30"))
emit("=== rocm-smi product names ===")
emit(run("/opt/rocm-7.2.4/bin/rocm-smi --showproductname 2>/dev/null | grep -E 'GPU\\[|Card' | head -n 20"))
emit("=== rocminfo GPU agents in order ===")
emit(run("rocminfo 2>/dev/null | awk '/^Agent/{a=$2} /Device Type/{dt=$NF} /Marketing Name/{print a, dt, $0}' | grep -i gpu | head -n 10"))
emit("=== rocminfo gfx targets ===")
emit(run("rocminfo 2>/dev/null | grep -E 'amdgcn-amd-amdhsa--gfx' | sort -u"))
LOGIC="~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1010"
emit("=== logic mapping sections ===")
inner = '''
import yaml, glob
KEYS_PT = ("DataType","DataTypeA","DataTypeB","ComputeDataType","OperationType","TransposeA","TransposeB","Activation")
for f in sorted(glob.glob("LOGICDIR/**/*.yaml", recursive=True)):
    d = yaml.safe_load(open(f))
    print("FILE:", f, "sections:", len(d))
    print(" header:", d[0])
    pt = d[1]
    print(" problemtype:", dict((k, pt.get(k)) for k in KEYS_PT if k in pt))
    print(" n solutions:", len(d[2]))
    for i, sec in enumerate(d):
        if i < 3: continue
        print(" section[%d] type=%s len=%s head=%s" % (i, type(sec).__name__, (len(sec) if hasattr(sec, "__len__") else "-"), str(sec)[:500]))
'''
emit(run("python3 - <<'PYEOF'\n" + inner.replace("LOGICDIR", LOGIC) + "PYEOF"))
emit("=== FP16 seed files + geometry + sizes ===")
inner2 = '''
import yaml, glob
KEYS = ["MacroTile0","MacroTile1","WorkGroup","ThreadTile","DepthU","WavefrontSize","VectorWidthA","VectorWidthB","LocalReadVectorWidth","GlobalReadVectorWidthA","GlobalReadVectorWidthB","NumThreads","ScheduleIterAlg","MatrixInstruction","EnableMatrixInstruction","ISA","SplitK","WorkGroupMapping","PrefetchGlobalRead","PrefetchLocalRead","MIWaveGroup","MIWaveTile","MIBlock","LdsNumBytes","AssertFree0ElementMultiple","AssertFree1ElementMultiple","GlobalSplitU","WorkGroupMappingXCC"]
for f in sorted(glob.glob("~/hipblaslt-gfx1010-seed/**/*.yaml", recursive=True)):
    d = yaml.safe_load(open(f))
    print("FILE:", f, "sections:", len(d))
    print(" header:", d[0])
    pt = d[1]
    print(" problemtype DataType:", pt.get("DataType"), "ComputeDataType:", pt.get("ComputeDataType"))
    for j, sol in enumerate(d[2]):
        print(" sol[%d]:" % j, dict((k, sol.get(k)) for k in KEYS if k in sol))
    for i, sec in enumerate(d):
        if i < 3: continue
        print(" section[%d] head=%s" % (i, str(sec)[:400]))
'''
emit(run("python3 - <<'PYEOF'\n" + inner2 + "PYEOF"))
emit("=== SB/DB seed copies geometry ===")
inner3 = '''
import yaml
KEYS = ["MacroTile0","MacroTile1","WorkGroup","ThreadTile","DepthU","WavefrontSize","VectorWidthA","VectorWidthB","LocalReadVectorWidth","GlobalReadVectorWidthA","GlobalReadVectorWidthB","NumThreads","ScheduleIterAlg","MatrixInstruction","EnableMatrixInstruction","ISA","SplitK","WorkGroupMapping","PrefetchGlobalRead","PrefetchLocalRead","LdsNumBytes","GlobalSplitU"]
for f in ["~/hipblaslt-seed-sb/gfx1010_SB_seed.yaml","~/hipblaslt-seed-db/gfx1010_DB_seed.yaml"]:
    d = yaml.safe_load(open(f))
    print("FILE:", f, "sections:", len(d))
    for j, sol in enumerate(d[2]):
        print(" sol[%d]:" % j, dict((k, sol.get(k)) for k in KEYS if k in sol))
    for i, sec in enumerate(d):
        if i < 3: continue
        print(" section[%d] head=%s" % (i, str(sec)[:300]))
'''
emit(run("python3 - <<'PYEOF'\n" + inner3 + "PYEOF"))
print("DONE_STAGE3_JOBA2", flush=True)
