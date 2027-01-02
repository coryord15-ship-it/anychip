import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
py = r'''
import yaml, glob, os
f = min(glob.glob(os.path.expanduser("~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1103/**/*.yaml"), recursive=True), key=os.path.getsize)
d = yaml.load(open(f), Loader=yaml.SafeLoader)
print("FILE", f)
print("HEADER", d[:4])
print("N_SECTIONS", len(d), "N_SOLUTIONS", len(d[5]) if len(d) > 5 else "?")
sols = d[5]
s0 = sols[0][0] if isinstance(sols[0], list) else sols[0]
print("SOL0_TYPE", type(sols[0]), "NKEYS", len(s0))
for k in ["KernelName","MatrixInstruction","MacroTile0","MacroTile1","WorkGroup","ThreadTile","DepthU","GlobalSplitU","LdsNumBytes","WavefrontSize","ISA","CUCount","ProblemType"]:
    if k in s0: print("SOL0", k, "=", s0[k])
mi = [ (s[0] if isinstance(s,list) else s).get("MatrixInstruction","ABSENT") for s in sols]
print("ALL_SOL_MATRIXINSTRUCTION", mi[:10])
'''
out.append("=== smallest gfx1103 solution anatomy ===")
out.append(run("python3 -c " + repr(py).replace("\\n", "\n") if False else "python3 << 'PYEOF'\n" + py + "\nPYEOF"))
print("HB anatomy done", flush=True)
out.append("=== SUPPORTED_ISA / makeIsaInfoMap ===")
out.append(run("grep -rn 'SUPPORTED_ISA\\|def makeIsaInfoMap' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/logic/run.py ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/logic/*.py 2>/dev/null | head -n 10"))
out.append("=== MatrixInstruction default ===")
out.append(run("grep -rn 'MatrixInstruction' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Configuration.py ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/SolutionStructs.py 2>/dev/null | head -n 8; ls ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/ | grep -i 'solution\\|config'"))
out.append("=== rocminfo gfx1010 ===")
out.append(run("rocminfo 2>/dev/null | grep -B2 -A12 'gfx1010' | head -n 40; lspci -nn | grep -i '5700\\|731f' | head -n 3"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/final.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB13", flush=True)
