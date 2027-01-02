import subprocess
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
TL = "~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
print(run(f"grep -n 'class \\|def __call__\\|kernel = \\|asmCaps' {TL}/Components/MAC_F16_HPA.py"), flush=True)
print(run(f"sed -n '2995,3045p' {TL}/KernelWriterAssembly.py"), flush=True)
print(run(f"grep -rn 'Fp16AltImpl' {TL}/Components/*.py {TL}/KernelWriterAssembly.py 2>/dev/null | head -n 12"), flush=True)
print("DONE_STAGE3_JOBH8", flush=True)
