import subprocess
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOGIC = "~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full"
print(run(f"grep -rl 'EnableMatrixInstruction: false' {LOGIC} | head -n 30"), flush=True)
inner = '''
import glob, yaml, os
LOGIC = "~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full"
hits = []
for f in glob.glob(LOGIC + "/**/*.yaml", recursive=True):
    try:
        txt = open(f).read()
    except Exception:
        continue
    if "EnableMatrixInstruction: false" not in txt:
        continue
    try:
        d = yaml.safe_load(open(f))
        pt = d[4]
        if pt.get("DataType") == 4:
            hits.append(f)
    except Exception:
        pass
print("VALU FP16 logic files:", len(hits))
for f in hits[:10]:
    print(" ", f)
if hits:
    d = yaml.safe_load(open(hits[0]))
    sol = d[5][0]
    for k in ("Fp16AltImpl","Fp16AltImplRound","MatrixInstruction","EnableMatrixInstruction","ISA","WavefrontSize","MacroTile0","MacroTile1","WorkGroup","ThreadTile","DepthU","GlobalReadVectorWidthA","GlobalReadVectorWidthB","LocalReadVectorWidth","ScheduleIterAlg","HighPrecisionAccumulate"):
        print("  ", k, "=", sol.get(k, "<ABSENT>"))
    print("  PT HighPrecisionAccumulate:", d[4].get("HighPrecisionAccumulate"), "ComputeDataType:", d[4].get("ComputeDataType"))
'''
print(run("python3 - <<'PYEOF'\n" + inner + "PYEOF"), flush=True)
print(run("grep -rn 'class FMA_F16_HPA_MAD_MIX\\|FMA_F16_HPA_MAD_MIX' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/TensileInstructions/ 2>/dev/null | head; grep -rln 'MAD_MIX' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/ | head"), flush=True)
print("DONE_STAGE3_JOBH6", flush=True)
