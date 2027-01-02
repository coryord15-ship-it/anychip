import subprocess, time

CMD = ('cd ~/anychip && PYTHONPATH=. ~/gpu-venv/bin/python -m live_battery --preflight; '
       'echo "exit=$?"; ls -l ~/gpu-venv/bin/python; '
       'for p in $(ls -d ~/*/bin/python ~/.*/bin/python 2>/dev/null); do '
       '$p -c "import torch,sys;print(sys.executable, torch.__version__, torch.cuda.is_available())" 2>/dev/null; done')

print("running verbatim via bash -lc; start:", time.strftime("%H:%M:%S"), flush=True)
p = subprocess.Popen(["bash", "-lc", CMD], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print("outer exit:", p.returncode, flush=True)
print("done", flush=True)
