import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
out=[]
def add(t, txt):
    out.append(f"===== {t} ====="); out.append(txt); print("HB", t, flush=True)
add("SB/DB structure", run("""python3 - <<'PYEOF'
import yaml, os
for name in ['SB','DB']:
    p=f'~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/Tests/unit/characterization/_codegen/data/gfx1100/{name}.yaml'
    d=yaml.safe_load(open(p))
    print(name, 'bytes', os.path.getsize(p), 'sections', len(d) if isinstance(d,list) else type(d))
    if isinstance(d,list):
        for i,sec in enumerate(d[:6]):
            print(' ', i, type(sec).__name__, str(sec)[:220])
        pt=d[4]; sols=d[5]
        print('  ProblemType DataType', pt.get('DataType'), 'A', pt.get('DataTypeA'), 'B', pt.get('DataTypeB'), 'Compute', pt.get('ComputeDataType'), 'HPA', pt.get('HighPrecisionAccumulate'))
        print('  nsolutions', len(sols))
        s=sols[0]
        for k in ['ISA','WavefrontSize','WorkGroup','ThreadTile','ThreadTile0','ThreadTile1','MacroTile0','MacroTile1','DepthU','MatrixInstruction','EnableMatrixInstruction','ScheduleIterAlg','LocalReadVectorWidth','VectorWidthA','VectorWidthB','GlobalReadVectorWidthA','GlobalReadVectorWidthB','CUCount','NumThreads','SolutionIndex']:
            print('   ', k, '=', s.get(k, '<absent>'))
        print('  sections 6..:', [str(x)[:80] for x in d[6:]])
PYEOF"""))
txt="\n".join(out)
open(os.path.expanduser('~/stage2-seed/jobu_sb.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE2_JOBU", flush=True)
