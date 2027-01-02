import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
BD = "~/src/rocblas-gfx1310-build"
print("=== build4.log around Tensile failure:", flush=True)
print(run(f"grep -an 'TensileCreateLibrary\\|Error\\|error\\|Traceback\\|Exception\\|No .* found\\|assert' {BD}/build4.log | head -25")[:1800], flush=True)
print("=== last 25 lines:", flush=True)
print(run(f"tail -25 {BD}/build4.log")[:1800], flush=True)
print("DONE_B4ERR", flush=True)
