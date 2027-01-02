import subprocess, os
def run(cmd, timeout=1800):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
print(run(f"{ENV} -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage3-fp16/attempt1 ~/stage3-fp16/attempt1-out HIP > ~/stage3-fp16/attempt1.log 2>&1; grep -n 'reject' ~/stage3-fp16/attempt1.log | head -n 20", timeout=1800), flush=True)
print(run("grep -n 'totalVectors\\|VectorWidth\\|NumThreads' ~/stage3-fp16/attempt1.log | head -n 10"), flush=True)
print("DONE_STAGE3_JOBG2", flush=True)
