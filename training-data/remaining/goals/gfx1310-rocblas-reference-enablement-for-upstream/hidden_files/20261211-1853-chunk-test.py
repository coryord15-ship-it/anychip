import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr)
    except Exception as e:
        return f"ERR {e}"
print("CHUNK_BEGIN", flush=True)
print(run("cat ~/bundle-chunks/chunk-aa").strip(), flush=True)
print("CHUNK_END", flush=True)
