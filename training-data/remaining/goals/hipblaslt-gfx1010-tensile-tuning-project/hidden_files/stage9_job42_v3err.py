import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job42.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== .s files present ===")
emit(run("ls ~/stage9-proof/lib-proof/build_tmp/*/assembly/*.s | sed 's/.*UserArgs_//;s/\\.s$//' | cut -c1-40"))
emit("=== errors/warnings in v3 log ===")
emit(run("grep -E 'FATAL|WARNING|Error|error' ~/stage9-proof/createlib-proof.log | grep -v 'error 3' | cut -c1-300 | head -12"))
emit("=== log tail ===")
emit(run("tail -n 6 ~/stage9-proof/createlib-proof.log | cut -c1-300"))
print("DONE_STAGE9_JOB42", flush=True)
