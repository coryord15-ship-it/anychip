import subprocess
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print(run("sed -n '161,240p' ~/stage3-fp16/attempt4.log"), flush=True)
print(run("grep -rn 'MAD_MIX' ~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite/tensilelite/ --include='*.py' | head -n 25"), flush=True)
print("DONE_STAGE3_JOBH5", flush=True)
