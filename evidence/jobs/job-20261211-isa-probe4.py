import subprocess
def run(cmd, timeout=180):
    try:
        p=subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("CCOB_SRC:", run("grep -rl 'CCOB' /home/user/src/rocm-libraries/shared/tensile 2>/dev/null | head -5; grep -rn 'CCOB' /home/user/src/rocm-libraries/shared/tensile/Tensile/*.py 2>/dev/null | head -15"), flush=True)
print("LZ4_TRY:", run("python3 -c \"import lz4; print('lz4 ok')\" 2>&1; python3 -c \"import zstandard; print('zstd ok')\" 2>&1"), flush=True)
print("DONE_PROBE4", flush=True)
