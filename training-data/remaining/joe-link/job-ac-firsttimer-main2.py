import subprocess, os, glob, time

CMD = ('cd ~/anychip && git fetch origin && git checkout main && git pull --ff-only origin main '
       '&& python3 -m anychip.firsttimer --sha $(git rev-parse HEAD) '
       '--torch-python ~/torch211-venv/bin/python')

print("running verbatim via bash -lc; start:", time.strftime("%H:%M:%S"), flush=True)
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
        print("no SUMMARY.md; contents:", os.listdir(latest), flush=True)
else:
    print("no results dir", flush=True)
print("done", flush=True)
