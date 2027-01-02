import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
os.makedirs(os.path.expanduser('~/stage3'), exist_ok=True)
LOG = os.path.expanduser('~/stage3/jobc_sizes.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
inner = '''
import yaml
FILES = {
 "SS": "~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1010/GridBased/gfx1010_Cijk_Ailk_Bjlk_SS_seed.yaml",
 "DD": "~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1010/Equality/gfx1010_Cijk_Ailk_Bjlk_DD_seed.yaml",
 "HSS": "~/hipblaslt-gfx1010-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml",
}
GEO = ["MacroTile0","MacroTile1","WorkGroup","ThreadTile","DepthU","WavefrontSize","VectorWidthA","VectorWidthB","LocalReadVectorWidth","GlobalReadVectorWidthA","GlobalReadVectorWidthB","ScheduleIterAlg","MatrixInstruction","EnableMatrixInstruction","ISA","SplitK","WorkGroupMapping","PrefetchGlobalRead","PrefetchLocalRead","LdsNumBytes","GlobalSplitU","NumThreads","AssertSummationElementMultiple","AssertFree0ElementMultiple","AssertFree1ElementMultiple","EdgeType","KernelLanguage","VectorWidth","NumElementsPerVectorA","NumElementsPerVectorB","LocalWriteUseAssignment","UseSgprForGRO"]
for tag, f in FILES.items():
    d = yaml.safe_load(open(f))
    print("=====", tag, f)
    print(" sections:", [type(x).__name__ for x in d])
    pt = d[4]
    print(" PT DataType:", pt.get("DataType"), "A:", pt.get("DataTypeA"), "B:", pt.get("DataTypeB"), "Compute:", pt.get("ComputeDataType"), "TransA:", pt.get("TransposeA"), "TransB:", pt.get("TransposeB"), "Activation:", pt.get("Activation"), pt.get("ActivationType"), "Batched:", pt.get("Batched"))
    sols = d[5]
    print(" n solutions:", len(sols))
    for j, sol in enumerate(sols):
        print("  sol[%d]:" % j, dict((k, sol.get(k)) for k in GEO if k in sol))
    logic = d[7]
    print(" logic entries:", len(logic))
    if logic and isinstance(logic[0], (list, tuple)):
        npos = len(logic[0][0])
        for p in range(npos):
            vals = sorted(set(e[0][p] for e in logic))
            print("  pos%d distinct(%d): %s" % (p, len(vals), vals[:12]))
        solidx = sorted(set(e[1][0] for e in logic))
        print("  solution indices used:", solidx)
    print(" logic type tag:", d[11], "| perf tag:", d[10])
'''
emit(run("python3 - <<'PYEOF'\n" + inner + "PYEOF"))
print("DONE_STAGE3_JOBC", flush=True)
