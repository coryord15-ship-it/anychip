import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job46.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
F = "~/stage7-fp16-seed/gfx1010_Cijk_Alik_Bljk_HSS_BH_Bias_HAS_SAV_UserArgs.yaml"
emit("=== solution entry starts + tail structure ===")
emit(run("grep -n '^- - ' " + F + "; echo ---; sed -n '745,760p' " + F + "; echo ---; awk 'NR>=750 && /^[A-Za-z-]/' " + F + " | head; echo ---; sed -n '840,855p' " + F))
print("DONE_STAGE9_JOB46", flush=True)
