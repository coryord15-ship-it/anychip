import subprocess

def run(cmd, tail=3500):
    print("### " + cmd, flush=True)
    p = subprocess.run(cmd, shell=True, executable="/bin/bash",
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    out = p.stdout
    print(out[-tail:] if len(out) > tail else out, flush=True)
    print("### rc=%d" % p.returncode, flush=True)

print("HEARTBEAT start", flush=True)
run("cat ~/stage5_emit_result.txt 2>/dev/null; ls ~/joe-link/jobs/ | grep -i stage5 | head -30")
run("grep -l 'create' ~/joe-link/jobs/*stage5*/job.py 2>/dev/null | head")
run("grep -rn 'SplitU' ~/stage5-fp16-seed/*.yaml")
run("WT=~/src/rocm-libraries-1010lt/projects/hipblaslt; grep -rh 'GlobalSplitU:' $WT/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/ 2>/dev/null | sort | uniq -c | head; echo ---ALG---; grep -rh 'GlobalSplitUAlgorithm' $WT/library/src/amd_detail/rocblaslt/src/Tensile/Logic/asm_full/ 2>/dev/null | sort | uniq -c | head")
print("HEARTBEAT done", flush=True)
