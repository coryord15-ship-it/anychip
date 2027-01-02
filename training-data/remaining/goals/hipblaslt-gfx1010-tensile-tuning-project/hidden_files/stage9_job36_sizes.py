import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job36.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
F = "~/stage7-fp16-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml"
emit("=== ProblemSizes block ===")
emit(run("grep -n 'ProblemSizes' " + F + "; awk '/^- ProblemSizes/,0' " + F + " | head -30"))
emit("=== solution 1 key geometry fields (lines 110-340) ===")
emit(run("sed -n '110,340p' " + F + " | grep -n 'WorkGroup\\|ThreadTile\\|MacroTile\\|SubGroup\\|NumThreads\\|DepthU\\|GlobalSplitU\\|SourceSwap\\|StoreVectorWidth\\|VectorWidth\\|WorkGroupMapping\\|LocalSplitU\\|NumWave' "))
print("DONE_STAGE9_JOB36", flush=True)
