import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job43.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== failing kernel identity + line 1350-1370 ===")
emit(run("S=$(ls ~/stage9-proof/lib-proof/build_tmp/*/assembly/*MT1Iztk*.s); echo $S; grep -m1 '\\.name: Cijk' \"$S\" | grep -oE 'MT[0-9]+x[0-9]+x[0-9]+|MIWT[0-9]+_[0-9]+|WG[0-9]+_[0-9]+_[0-9]+'; sed -n '1352,1368p' \"$S\""))
emit("=== other kernel identity ===")
emit(run("S=$(ls ~/stage9-proof/lib-proof/build_tmp/*/assembly/*MT8v5Qs*.s); grep -m1 '\\.name: Cijk' \"$S\" | grep -oE 'MT[0-9]+x[0-9]+x[0-9]+|MIWT[0-9]+_[0-9]+|WG[0-9]+_[0-9]+_[0-9]+'"))
print("DONE_STAGE9_JOB43", flush=True)
