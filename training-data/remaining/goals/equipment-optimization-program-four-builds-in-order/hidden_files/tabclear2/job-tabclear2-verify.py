import subprocess

def run(cmd):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30, executable="/bin/bash")
        return (r.stdout or "") + (r.stderr or "")
    except Exception as ex:
        return f"ERR {ex}"

print("=== WAITER LOG (tail) ===")
print(run("tail -n 12 ~/joe-link/restart-waiter.log"))
print("=== SERVICE ===")
print(run("systemctl --user is-active joe-link.service; systemctl --user show joe-link.service -p ActiveEnterTimestamp -p MainPID"))
print("=== RECORDS ON DISK (phases files still present) ===")
print(run("ls -la ~/joe-link/opt-*-phases.json"))
print("=== BACKUP ===")
print(run("ls -la ~/joe-link/joe-link-linux.py.bak-*-opt-clear-finished-tabs"))
print("[done] tabclear2-verify")
