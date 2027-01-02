import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=1200):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job60.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== run stage3 probe against standalone-built SS library ===")
emit(run("cd ~/stage9-proof && timeout 900 ./probe_ss_ctl > ~/stage9-proof/probe_ss_out.txt 2>&1; echo EXIT=$?; cat ~/stage9-proof/probe_ss_out.txt", timeout=1000))
print("DONE_STAGE9_JOB60", flush=True)
