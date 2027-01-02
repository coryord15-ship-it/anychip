import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
TL="~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
out.append("=== Common/Architectures SUPPORTED_ISA ===")
out.append(run(f"grep -n 'gfx1010\\|gfx1011\\|gfx1012\\|(10, 1' {TL}/Common/Architectures.py | head -n 15; grep -n 'SUPPORTED_ISA' {TL}/Common/Architectures.py | head -n 5"))
out.append("=== valid_matrix_instruction head ===")
out.append(run(f"sed -n '1,50p' {TL}/logic/valid_matrix_instruction.py"))
print("HB mid", flush=True)
out.append("=== 5700 XT CU / wavefront / cache ===")
out.append(run("rocminfo | sed -n '/5700 XT/,/^  Pool/p' | grep -i 'compute unit\\|wavefront\\|max clock\\|cache' | head -n 12; rocminfo | grep -A30 'Name:.*gfx1010' | grep -i 'compute unit' | head -n 2"))
out.append("=== tensilelite CLI help (create-library) ===")
out.append(run(f"cd ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite && timeout 120 python3 -m tensilelite create-library --help 2>&1 | head -n 30"))
out.append("=== benchmark config examples ===")
out.append(run(f"find {TL}/Tests -name '*.yaml' | head -n 10; grep -rln 'BenchmarkProblems' {TL}/Tests --include='*.yaml' 2>/dev/null | head -n 3"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/archtable.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB14", flush=True)
