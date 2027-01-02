import subprocess, os
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip()
out=[]
print("HB start", flush=True)
TL="~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
out.append("=== tensilelite CLI subcommands ===")
out.append(run(f"grep -n 'add_parser\\|subcommands\\|\"benchmark\\|create-library\\|logic' {TL}/cli.py | head -n 30"))
out.append("=== build python command ===")
out.append(run("grep -rn '_python_command' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/cmake/hipblaslt_codegen.cmake | head -n 5; grep -i 'python.*executable\\|TENSILE.*PYTHON\\|VIRTUAL_ENV' ~/hipblaslt-1010-build/CMakeCache.txt | head -n 8"))
print("HB mid", flush=True)
out.append("=== tuning config example ===")
out.append(run(f"F=$(grep -rln 'SolutionParameters' {TL}/Tests --include='*.yaml' 2>/dev/null | head -n 1); echo CFG=$F; head -n 45 \"$F\" 2>/dev/null"))
out.append("=== gfx1010 cache block ===")
out.append(run("rocminfo | sed -n '/Marketing Name:.*5700/,/Pool 0/p' | grep -i 'size\\|cache' | head -n 14"))
txt="\n".join(out)
open(os.path.expanduser('~/stage1-survey/cli.txt'),'w').write(txt)
print(txt[:7000])
print("DONE_STAGE1_JOB15", flush=True)
