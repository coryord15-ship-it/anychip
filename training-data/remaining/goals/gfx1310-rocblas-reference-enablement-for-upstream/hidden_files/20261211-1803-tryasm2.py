import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
SP = "~/src/rocblas-gfx1310-build/virtualenv/lib/python3.12/site-packages/Tensile"
print("=== tryAssembler body 2288-2365:", flush=True)
print(run(f"sed -n '2288,2365p' {SP}/Common.py")[:3300], flush=True)
print("=== probe-asm1 log: probing lines:", flush=True)
print(run("grep -an 'Probing\\|Assembler\\|assembler' /tmp/probe-asm1.log | head -8")[:700], flush=True)
print("DONE_TRYASM2", flush=True)
