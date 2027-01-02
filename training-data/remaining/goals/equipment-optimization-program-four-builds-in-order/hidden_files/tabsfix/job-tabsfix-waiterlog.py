import subprocess

def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, executable="/bin/bash")
        return (r.stdout or "") + (r.stderr or "")
    except Exception as ex:
        return f"ERR {ex}"

print("=== WAITER LOG (tail) ===")
print(run("tail -n 25 ~/joe-link/restart-waiter.log"))
print("=== WAITER PROCESS ===")
print(run("pgrep -af restart-waiter; echo rc=$?"))
print("=== SERVICE ===")
print(run("systemctl --user is-active joe-link.service; systemctl --user show joe-link.service -p ActiveEnterTimestamp -p MainPID"))
print("[done] tabsfix-waiterlog")
