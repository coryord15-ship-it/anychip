import subprocess
def run(cmd, timeout=300):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout+p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
T = "~/src/rocm-libraries-1310/shared/tensile/Tensile"
print("=== CreateLibrary 1470-1520:", flush=True)
print(run(f"sed -n '1470,1520p' {T}/TensileCreateLibrary.py"), flush=True)
print("=== supportedArchs assignments:", flush=True)
print(run(f"grep -rn 'supportedArchs\\s*=' {T}/*.py | head -6; grep -rn 'SupportedArchitectures' {T}/Common.py | head -8"), flush=True)
print("DONE_TENSILE_SRC2", flush=True)
