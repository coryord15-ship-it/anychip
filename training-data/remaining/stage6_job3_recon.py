import subprocess

def run(cmd, tail=6000):
    print("### " + cmd, flush=True)
    p = subprocess.run(cmd, shell=True, executable="/bin/bash",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.stdout
    print(out[-tail:] if len(out) > tail else out, flush=True)
    print("### rc=%d" % p.returncode, flush=True)

print("HEARTBEAT start", flush=True)
run("cat ~/joe-link/jobs/20261212-071738-stage5-job9-emit/job.py")
print("HEARTBEAT done", flush=True)
