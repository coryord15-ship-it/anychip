import subprocess
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
TL = "~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite"
print(run(f"cat {TL}/Components/MAC_F16_HPA.py"), flush=True)
print(run(f"sed -n '2980,3060p' {TL}/KernelWriterAssembly.py"), flush=True)
print("DONE_STAGE3_JOBH7", flush=True)
