import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job58.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
emit("=== control probe mismatch details ===")
emit(run("grep -E 'mismatches|MISMATCH' ~/stage9-proof/probe_out6.txt | head -14"))
emit("=== stage3 probe interface ===")
emit(run("ls ~/stage3/probe/; grep -nE 'int main|argv|hipSetDevice|getenv' ~/stage3/probe/probe.cpp | head"))
emit("=== SS seed location ===")
emit(run("find ~/src/rocm-libraries-1010lt/projects/hipblaslt -name '*SS*seed*.yaml' | head; ls ~/stage3-fp32 2>/dev/null | head"))
print("DONE_STAGE9_JOB58", flush=True)
