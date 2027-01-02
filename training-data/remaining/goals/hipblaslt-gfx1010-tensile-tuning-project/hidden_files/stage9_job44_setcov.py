import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job44.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== exact line 1361 ===")
emit(run("S=$(ls ~/stage9-proof/lib-proof/build_tmp/*/assembly/*MT1Iztk*.s); sed -n '1361p' \"$S\"; awk 'NR==1361{print substr($0,1,14)\"[COL15>\"substr($0,15,30)}' \"$S\""))
emit("=== .set coverage in failing .s ===")
emit(run("S=$(ls ~/stage9-proof/lib-proof/build_tmp/*/assembly/*MT1Iztk*.s); grep -c '^\\.set' \"$S\"; grep '^\\.set vgprValuB_X0_I0\\b\\|^\\.set vgprValuA_X0_I0\\b\\|^\\.set vgprLocalReadAddrB\\b' \"$S\"; grep -o 'vgprValuB_X[0-9]_I[0-9]' \"$S\" | sort -u | head"))
emit("=== .set coverage in sol3 .s ===")
emit(run("S=$(ls ~/stage9-proof/lib-proof/build_tmp/*/assembly/*MT8v5Qs*.s); grep '^\\.set vgprValuB_X0_I0\\b\\|^\\.set vgprValuA_X0_I0\\b' \"$S\"; ls ~/stage9-proof/lib-proof/build_tmp/*/assembly/"))
print("DONE_STAGE9_JOB44", flush=True)
