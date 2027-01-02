import subprocess, os
def run(cmd, tail=4500):
    print("### " + cmd, flush=True)
    p = subprocess.run(cmd, shell=True, executable="/bin/bash",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.stdout
    print(out[-tail:] if len(out) > tail else out, flush=True)
    print("### rc=%d" % p.returncode, flush=True)

print("HEARTBEAT start", flush=True)
run("grep -n -i 'reject' ~/stage6_emit.log | head -n 30")
run("grep -n -B4 -A2 'Any rejection' ~/stage6_emit.log | head -n 60")
run("grep -c 'GSU1' ~/stage6-fp16-seed-nongsu/*.yaml; grep -n 'SolutionName' ~/stage6-fp16-seed-nongsu/*.yaml | head; sed -n '100,130p' ~/stage6-fp16-seed-nongsu/*.yaml")
print("HEARTBEAT done", flush=True)
