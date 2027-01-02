import subprocess

def run(cmd, timeout=300):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"

print("PROGRESS label=verify done=0 total=3 value=list", flush=True)
print(run("ls -la /mnt/nvme-stage/joe-link-downloads/"), flush=True)
print("PROGRESS label=verify done=1 total=3 value=hash", flush=True)
print(run("cd /mnt/nvme-stage/joe-link-downloads && sha256sum qwen2.5-0.5b-instruct-q3_k_m.gguf qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf qwen2.5-7b-instruct-q4_k_m-00002-of-00002.gguf", timeout=280), flush=True)
print("PROGRESS label=verify done=2 total=3 value=log", flush=True)
print(run("tail -25 /mnt/nvme-stage/joe-link-downloads/dlm.log"), flush=True)
print("PROGRESS label=verify done=3 total=3 value=done", flush=True)
print("VERIFY_DONE", flush=True)
