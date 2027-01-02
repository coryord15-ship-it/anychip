import subprocess, os, glob, time

CMDS = [
    "cd ~/anychip && git fetch origin && git checkout main && git pull --ff-only origin main",
    "cd ~/anychip && ~/torch211-venv/bin/python anychip_cli.py census --pinned",
    "cd ~/anychip && python3 -m anychip.firsttimer --sha $(git rev-parse HEAD) --torch-python ~/torch211-venv/bin/python",
]

for i, cmd in enumerate(CMDS, 1):
    print(f"===== COMMAND {i}: {cmd}", flush=True)
    print("start:", time.strftime("%H:%M:%S"), flush=True)
    p = subprocess.Popen(["bash", "-lc", cmd], stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        print(line, end="", flush=True)
    p.wait()
    print(f"===== COMMAND {i} exit: {p.returncode}", flush=True)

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
