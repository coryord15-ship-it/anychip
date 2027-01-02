import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print(run("grep -aB3 -A18 'FAILED:' ~/src/llvm-staging-build/install2.log | head -50"), flush=True)
print("DONE_CRT_ERR", flush=True)
