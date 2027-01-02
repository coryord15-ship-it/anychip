import subprocess
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print(run("grep -n 'FMA_F16\\|TypeError\\|Generating\\|Number of solutions\\|Total kernels\\|DONE\\|KernelName\\|Cijk_' ~/stage3-fp16/attempt4.log | head -n 40"), flush=True)
print(run("sed -n '/TypeError/,+0p' ~/stage3-fp16/attempt4.log; grep -n 'Traceback' ~/stage3-fp16/attempt4.log | head; awk 'NR>=1 && /FMA_F16_HPA/{print NR\": \"$0}' ~/stage3-fp16/attempt4.log | head -n 5"), flush=True)
print(run("grep -n 'def __call__\\|class FMA_F16_HPA_MAD_MIX\\|FMA_F16_HPA_MAD_MIX' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/TensileInstructions/*.py ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/**/*.py 2>/dev/null | head -n 15"), flush=True)
print("DONE_STAGE3_JOBH4", flush=True)
