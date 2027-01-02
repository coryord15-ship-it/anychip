import subprocess, os, glob, time

CMD = ('cd ~ && { [ -d anychip ] || git clone git@github.com:coryord15-ship-it/anychip.git; } '
       '&& cd anychip && git fetch origin && git checkout main && git pull --ff-only origin main '
       '&& TP=$(ls -d ~/gpu-venv/bin/python ~/*/gpu-venv/bin/python 2>/dev/null | head -1) '
       '&& python3 -m anychip.firsttimer --sha ceb1829d654554a2102424a9491a54e1e327aa07 '
       '--torch-python "$TP" --max-cells 50')

print("running Grok's command verbatim via bash -lc", flush=True)
print("start:", time.strftime("%H:%M:%S"), flush=True)
p = subprocess.Popen(["bash", "-lc", CMD], stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:
    print(line, end="", flush=True)
p.wait()
print("command exit:", p.returncode, flush=True)

base = os.path.expanduser("~/anychip/results/first-timer")
dirs = sorted(glob.glob(os.path.join(base, "*")), key=os.path.getmtime)
if dirs:
    latest = dirs[-1]
    print("latest results dir:", latest, flush=True)
    sm = os.path.join(latest, "SUMMARY.md")
    if os.path.isfile(sm):
        print("===== SUMMARY.md BEGIN =====", flush=True)
        with open(sm) as f:
            print(f.read(), flush=True)
        print("===== SUMMARY.md END =====", flush=True)
    else:
        print("no SUMMARY.md in latest dir; contents:", os.listdir(latest), flush=True)
else:
    print("no results/first-timer dir found", flush=True)
print("done", flush=True)
