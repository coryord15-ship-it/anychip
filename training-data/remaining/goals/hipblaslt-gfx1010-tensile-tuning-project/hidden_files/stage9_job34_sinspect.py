import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job34.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== lib-out2 library dir ===")
emit(run("find ~/stage9-proof/lib-out2/library -type f | head; ls ~/stage9-proof/lib-out2/build_tmp/LIB-OUT2/assembly/"))
S = run("ls ~/stage9-proof/lib-out2/build_tmp/LIB-OUT2/assembly/*.s").strip().split('\n')[0]
emit("=== .s identity + VALUSwap census ===")
emit(run("grep -c 'VALUSwap' '" + S + "'; grep -m2 -n 'VALUSwap\\|ComputeStoreVgprs' '" + S + "' | cut -c1-160"))
emit("=== v-1 / s-1 operand census in .s ===")
emit(run("grep -c 'v-1\\bs-1\\b' '" + S + "'; grep -oE '\\bv-1\\b|\\bs-1\\b' '" + S + "' | sort | uniq -c"))
emit("=== amdhsa metadata ===")
emit(run("grep -A25 'amdhsa.kernels' '" + S + "' | grep -E 'name|vgpr|sgpr|group_segment|private' | head -12"))
emit("=== which solution: logic yaml in lib-out2 ===")
emit(run("find ~/stage9-proof/lib-out2 -name '*.yaml' | head -3; grep -l 'MT16' ~/stage9-proof/lib-out2/library/gfx1010/*.yaml 2>/dev/null; ls ~/stage9-proof/lib-out2/library/gfx1010/ 2>/dev/null"))
print("DONE_STAGE9_JOB34", flush=True)
