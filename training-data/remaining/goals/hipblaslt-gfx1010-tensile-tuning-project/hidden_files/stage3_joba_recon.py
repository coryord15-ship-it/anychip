import subprocess, os, json
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
os.makedirs(os.path.expanduser('~/stage3'), exist_ok=True)
out = []
def emit(s):
    out.append(s); print(s, flush=True)

emit("=== rocm-smi device list + VRAM ===")
emit(run("/opt/rocm-7.2.4/bin/rocm-smi --showproductname --showmeminfo vram 2>/dev/null | head -n 80"))
emit("=== rocminfo agents (name / gfx / marketing) ===")
emit(run("rocminfo 2>/dev/null | grep -E '^  Name:|^  Marketing Name:|gfx' | head -n 40"))
emit("=== hip device enumeration via rocminfo order ===")
emit(run("rocminfo 2>/dev/null | grep -B2 -A8 'Device Type:.*GPU' | grep -E 'Name:|Marketing|Device Type' | head -n 30"))
emit("=== install tree ===")
emit(run("ls ~/hipblaslt-gfx1010-install; echo ---; ls ~/hipblaslt-gfx1010-install/lib; echo ---; ls -la ~/hipblaslt-gfx1010-install/lib/hipblaslt/library/ 2>/dev/null; ls -la ~/hipblaslt-gfx1010-install/lib/hipblaslt/library/gfx1010/ 2>/dev/null | head -n 30; echo ---; find ~/hipblaslt-gfx1010-install -name '*bench*' -o -name '*test*' -type f 2>/dev/null | head"))
emit("=== rocblas side install ===")
emit(run("ls ~/rocblas-gfx1010-install/lib/rocblas/library/gfx1010/ 2>/dev/null | head; du -sh ~/rocblas-gfx1010-install 2>/dev/null"))
emit("=== worktree gfx1010 logic files ===")
LOGIC="~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/gfx1010"
emit(run(f"ls -laR {LOGIC}"))
emit("=== logic mapping sections (sizes -> solutions) ===")
emit(run(f"""python3 - <<'PYEOF'
import yaml, glob
for f in sorted(glob.glob("{LOGIC}/**/*.yaml", recursive=True)):
    d = yaml.safe_load(open(f))
    print("FILE:", f, "sections:", len(d))
    print(" header:", d[0])
    pt = d[1]
    print(" problemtype keys sample:", {k: pt.get(k) for k in ('DataType','DataTypeA','DataTypeB','ComputeDataType','OperationType','TransposeA','TransposeB') if k in pt})
    print(" n solutions:", len(d[2]) if isinstance(d[2], list) else type(d[2]))
    for i, sec in enumerate(d):
        if i < 3: continue
        s = str(sec)
        print(f" section[{i}] type={type(sec).__name__} len={len(sec) if hasattr(sec,'__len__') else '-'} head={s[:400]}")
PYEOF"""))
emit("=== FP16 seed dir ===")
emit(run("ls -la ~/hipblaslt-gfx1010-seed/ 2>/dev/null; ls ~/hipblaslt-seed-sb ~/hipblaslt-seed-db 2>/dev/null"))
emit("=== FP16 seed solution geometry fields + sizes ===")
emit(run("""python3 - <<'PYEOF'
import yaml, glob
KEYS = ['MacroTile0','MacroTile1','WorkGroup','ThreadTile','DepthU','WavefrontSize','VectorWidthA','VectorWidthB','LocalReadVectorWidth','GlobalReadVectorWidthA','GlobalReadVectorWidthB','NumThreads','ScheduleIterAlg','MatrixInstruction','EnableMatrixInstruction','ISA','DataType','SplitK','WorkGroupMapping','PrefetchGlobalRead','PrefetchLocalRead','ThreadTile0','ThreadTile1','MIWaveGroup','MIWaveTile','MIBlock','NumElementsPerVectorA','NumElementsPerVectorB','VectorWidth','GlobalReadVectorWidth','LocalWriteUseAssignment']
for f in sorted(glob.glob("~/hipblaslt-gfx1010-seed/**/*.yaml", recursive=True)):
    d = yaml.safe_load(open(f))
    print("FILE:", f, "sections:", len(d))
    print(" header:", d[0])
    for j, sol in enumerate(d[2]):
        print(f" sol[{j}]:", {k: sol.get(k) for k in KEYS if k in sol})
    for i, sec in enumerate(d):
        if i < 3: continue
        print(f" section[{i}] head={str(sec)[:300]}")
PYEOF"""))
emit("=== SB/DB fixture geometry (reference) ===")
emit(run("""python3 - <<'PYEOF'
import yaml
KEYS = ['MacroTile0','MacroTile1','WorkGroup','ThreadTile','DepthU','WavefrontSize','VectorWidthA','VectorWidthB','LocalReadVectorWidth','GlobalReadVectorWidthA','GlobalReadVectorWidthB','NumThreads','ScheduleIterAlg','MatrixInstruction','EnableMatrixInstruction','ISA','SplitK','WorkGroupMapping']
for f in ["~/hipblaslt-seed-sb/gfx1010_SB_seed.yaml","~/hipblaslt-seed-db/gfx1010_DB_seed.yaml"]:
    try:
        d = yaml.safe_load(open(f))
    except Exception as e:
        print("ERR", f, e); continue
    print("FILE:", f)
    for j, sol in enumerate(d[2]):
        print(f" sol[{j}]:", {k: sol.get(k) for k in KEYS if k in sol})
PYEOF"""))
emit("=== compilers ===")
emit(run("ls /opt/rocm-7.2.4/bin/ | grep -E 'amdclang|hipcc' ; /opt/rocm-7.2.4/bin/amdclang++ --version | head -n 2"))
open(os.path.expanduser('~/stage3/joba_recon.txt'),'w').write("\n".join(out))
print("DONE_STAGE3_JOBA", flush=True)
