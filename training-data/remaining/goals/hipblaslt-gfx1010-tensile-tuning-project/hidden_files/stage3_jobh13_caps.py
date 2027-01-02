import subprocess
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
TL = "~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
print(run(f"grep -rn 'asmCaps' {TL}/KernelWriter.py | head -n 6; grep -rn 'def getCaps\\|AsmCaps\\|asmCaps' {TL}/../rocisa/rocisa/*.py 2>/dev/null | head -n 10"), flush=True)
print(run("ls ~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/ | head -n 30"), flush=True)
print(run("grep -rn 'v_dot2_f32_f16' ~/hipblaslt-1010-build/tensilelite/rocisa/ 2>/dev/null | head -n 6"), flush=True)
print("DONE_STAGE3_JOBH13", flush=True)
