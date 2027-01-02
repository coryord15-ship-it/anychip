import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("sed -n '500,562p' ~/joe-link/joe-link-linux.py")[:7000], flush=True)
print("DONE_AGENT_READ", flush=True)
