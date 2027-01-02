import subprocess, os, json, glob

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return (r.stdout or "") + (r.stderr or "")
    except Exception as ex:
        return f"ERR {ex}"

SRC = "~/joe-link/joe-link-linux.py"
print("=== ROUTE/PHASE GREP ===")
print(run(f"grep -n 'phases\\|/opt/\\|opt_' {SRC} | grep -v 'optBar\\|optCounts\\|optCurrent\\|optStatus\\|optRollup\\|OPTLABELS\\|OPTKEYS' | head -60"))
print("=== OPT HANDLER BLOCK ===")
print(run(f"grep -n 'def .*opt\\|startswith(\\'/opt\\|startswith(\\\"/opt\\|== \\'/opt\\|phases.json' {SRC} | head -30"))
print("=== SWEEP PHASES FILE HEAD ===")
print(run("head -c 900 ~/joe-link/opt-sweep-phases.json"))
print()
print("=== POWER PHASES FILE HEAD ===")
print(run("head -c 500 ~/joe-link/opt-power-phases.json"))
print()
print("=== PHASES FILES PRESENT ===")
print(run("ls -la ~/joe-link/*phases.json"))
print("=== HTDIAG RECORD SEARCH ===")
print(run("ls -la ~/htdiag/ 2>/dev/null | head; find ~ -maxdepth 3 -name '*hiptensor*diagnosis*' -o -maxdepth 3 -name 'record-hiptensor*' 2>/dev/null | head"))
print("[done] tabsfix-probe")
