import subprocess, os

SRC = "~/joe-link/joe-link-linux.py"
src = open(SRC).read()
lines = src.splitlines()
print("SRC_LEN", len(src), "LINES", len(lines))

NEEDLES = ["tabOpt", "pageOpt", "tabOptGrab", "tabJobs", "tabMon", "OPTKEYS", "OPTLABELS",
           "let TAB=", "tickOpt", "not in (", "tickPlan", "show('"]
for i, l in enumerate(lines):
    if any(n in l for n in NEEDLES):
        print(f"L{i}: {l[:400]}")

def run(cmd):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30, executable="/bin/bash")
        return (r.stdout or "") + (r.stderr or "")
    except Exception as ex:
        return f"ERR {ex}"

print("=== WAITER PROCESS ===")
print(run("pgrep -af restart-waiter; echo rc=$?"))
print("=== WAITER LOG TAIL ===")
print(run("tail -n 6 ~/joe-link/restart-waiter.log"))
print("=== SERVICE ===")
print(run("systemctl --user is-active joe-link.service; systemctl --user show joe-link.service -p ActiveEnterTimestamp -p MainPID"))
print("=== BACKUPS (latest 4) ===")
print(run("ls -t ~/joe-link/joe-link-linux.py.bak-* | head -4"))
print("[done] tabclear2-probe")
