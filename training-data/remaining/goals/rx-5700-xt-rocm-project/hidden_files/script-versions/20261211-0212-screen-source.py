#!/usr/bin/env python3
"""Read screen.cpp's argument handling and find how the full sweep
drove it per-shape. Pure reading, no GPU work.
"""
import subprocess, os

WORK = "~/joe-link/gap-probe"

def run(cmd, timeout=120, cwd=WORK):
    env = dict(os.environ)
    env["PATH"] = "/opt/rocm/bin:" + env.get("PATH", "")
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd, env=env)
        return r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return f"HANG after {timeout}s"

print(run("ls -la; ls *.py *.sh *.txt 2>/dev/null | head -40"), flush=True)
print(run("grep -rn 'screen1201' --include='*.py' --include='*.sh' . 2>/dev/null | grep -v Binary | head -20"), flush=True)
print(run("grep -n 'argv\\|getenv\\|SCREEN\\|int main' screen.cpp | head -30"), flush=True)
print(run("awk '/int main/,/^}/' screen.cpp | head -80"), flush=True)
print("DONE_SCREEN_SOURCE", flush=True)
