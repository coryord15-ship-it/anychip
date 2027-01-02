import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job40.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== failing kernel names (MT/WG fragments) ===")
emit(run("grep -o 'Cijk_Alik_Bljk_HSS_BH_Bias_HA_S_SAV_UserArgs_MT[0-9x]*' ~/stage9-proof/createlib-proof.log | sort | uniq -c; grep 'error 3' ~/stage9-proof/createlib-proof.log | grep -oE 'MT[0-9]+x[0-9]+x[0-9]+|WG[0-9]+_[0-9]+_[0-9]+|MIWT[0-9]+_[0-9]+' | sort | uniq -c"))
emit("=== validation lines ===")
emit(run("grep -E 'reject|Reject|Keep|Total' ~/stage9-proof/createlib-proof.log | head -8"))
emit("=== WARNING half lines ===")
emit(run("grep -c 'half requires' ~/stage9-proof/createlib-proof.log; grep -m2 'NumElementsPerBatch' ~/stage9-proof/createlib-proof.log"))
emit("=== generated .s files ===")
emit(run("ls ~/stage9-proof/lib-proof/build_tmp/*/assembly/ 2>/dev/null"))
print("DONE_STAGE9_JOB40", flush=True)
