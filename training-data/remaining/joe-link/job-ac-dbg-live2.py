import subprocess, time

CMD = ('cd ~/anychip && SP=$(.venv/bin/python -c "import site;print(site.getsitepackages()[0])") '
       '&& PYTHONPATH=.:$SP ~/torch211-venv/bin/python -m live_battery --live --catalog planned '
       '--device gpu0 --out /tmp/ac-dbg --max-cells 5 2>&1 | tail -30')

print("running verbatim via bash -lc; start:", time.strftime("%H:%M:%S"), flush=True)
p = subprocess.Popen(["bash", "-lc", CMD], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print("outer exit:", p.returncode, flush=True)
print("done", flush=True)
