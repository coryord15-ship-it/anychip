import subprocess
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
T = "~/src/rocm-libraries-1310/shared/tensile/Tensile"
print("=== Common.py 330-360:", flush=True)
print(run(f"sed -n '330,360p' {T}/Common.py"), flush=True)
print("=== Common.py 2680-2700:", flush=True)
print(run(f"sed -n '2680,2700p' {T}/Common.py"), flush=True)
print("=== AsmCaps.py 1352-1372:", flush=True)
print(run(f"sed -n '1352,1372p' {T}/AsmCaps.py"), flush=True)
print("=== AsmCaps.py 1502-1522:", flush=True)
print(run(f"sed -n '1502,1522p' {T}/AsmCaps.py"), flush=True)
print("=== gfx1201 in Code.py / KernelWriterAssembly.py:", flush=True)
print(run(f"grep -n 'gfx1201' {T}/Code.py {T}/KernelWriterAssembly.py | head -10"), flush=True)
print("DONE_TENSILE_SITES", flush=True)
