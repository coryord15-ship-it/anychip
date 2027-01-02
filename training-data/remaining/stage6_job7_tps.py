import subprocess
def run(cmd, tail=4500):
    print("### " + cmd, flush=True)
    p = subprocess.run(cmd, shell=True, executable="/bin/bash",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.stdout
    print(out[-tail:] if len(out) > tail else out, flush=True)
    print("### rc=%d" % p.returncode, flush=True)

print("HEARTBEAT start", flush=True)
TL = "~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
run(f"sed -n '3040,3080p' {TL}/SolutionStructs/Solution.py")
run("grep -n 'TileProcessingStrategy\\|Persistent' ~/stage6-fp16-seed-nongsu/*.yaml | head -n 20")
run(f"grep -rh 'TileProcessingStrategy:' ~/src/rocm-libraries-1010lt/projects/hipblaslt/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/ 2>/dev/null | sort | uniq -c | sort -rn | head")
print("HEARTBEAT done", flush=True)
