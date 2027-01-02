import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("systemctl --user cat joe-link-agent 2>/dev/null | grep -E 'ExecStart|WorkingDirectory' | head -4")[:300], flush=True)
print(run("grep -rn \"do_GET\\|do_POST\\|self.path\\|route\\|@app\" ~/joe-link/*.py 2>/dev/null | head -30; ls ~/joe-link/ 2>/dev/null | head")[:1500], flush=True)
print("DONE_ROUTES", flush=True)
