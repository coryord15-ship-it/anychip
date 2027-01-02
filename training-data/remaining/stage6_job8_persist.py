import subprocess
def run(cmd, tail=3000):
    print("### " + cmd, flush=True)
    p = subprocess.run(cmd, shell=True, executable="/bin/bash",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.stdout
    print(out[-tail:] if len(out) > tail else out, flush=True)
    print("### rc=%d" % p.returncode, flush=True)

print("HEARTBEAT start", flush=True)
TL = "~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
run(f"grep -rn 'def isPersistent' {TL}/ | head; grep -rn -A6 'def isPersistent' {TL}/SolutionStructs/Solution.py {TL}/Common/*.py 2>/dev/null | head -n 30")
run(f"grep -rn 'TileProcessingStrategy' {TL}/Common/DataType.py {TL}/SolutionStructs/Problem.py 2>/dev/null | head; grep -rln 'class TileProcessingStrategy\\|TileProcessingStrategy.*Enum' {TL}/ | head")
print("HEARTBEAT done", flush=True)
