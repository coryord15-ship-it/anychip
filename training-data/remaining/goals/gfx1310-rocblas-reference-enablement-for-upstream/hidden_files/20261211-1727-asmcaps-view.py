import subprocess
def run(cmd, timeout=120):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
T = "~/src/rocm-libraries-1310/shared/tensile/Tensile"
print("=== AsmCaps 1340-1380:", flush=True)
print(run(f"sed -n '1340,1380p' {T}/AsmCaps.py"), flush=True)
print("=== AsmCaps 1495-1530:", flush=True)
print(run(f"sed -n '1495,1530p' {T}/AsmCaps.py"), flush=True)
print("DONE_ASMCAPS_VIEW", flush=True)
