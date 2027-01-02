import subprocess, time

CMD = ('cd ~/anychip && SP=$(.venv/bin/python -c "import site;print(site.getsitepackages()[0])") '
       '&& PYTHONPATH=.:$SP ~/torch211-venv/bin/python anychip_cli.py census --pinned')

print("running bridged variant via bash -lc; start:", time.strftime("%H:%M:%S"), flush=True)
p = subprocess.Popen(["bash", "-lc", CMD], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print("command exit:", p.returncode, flush=True)
print("done", flush=True)
