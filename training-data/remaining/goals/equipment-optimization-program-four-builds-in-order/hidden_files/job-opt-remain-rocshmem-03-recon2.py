import subprocess, os
os.nice(10)
def run(cmd, timeout=300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr).strip(), r.returncode
def show(label, cmd, timeout=300):
    out, rc = run(cmd, timeout)
    print(f"=== {label} rc={rc} ==="); print(out[:5500]); return out
S="~/src/rocshmem"
show("git state", f"cd {S} && git rev-parse HEAD && git branch --show-current && git status --porcelain | head -3")
show("README top 1-90", f"sed -n '1,90p' {S}/README.md")
show("build_configs ls + ipc_single", f"ls {S}/scripts/build_configs/; echo ===IPC_SINGLE===; cat {S}/scripts/build_configs/ipc_single")
show("ro_ipc + gda scripts", f"cat {S}/scripts/build_configs/ro_ipc; echo ===; ls {S}/scripts/build_configs/ | grep -i gda")
print("[done] rocshmem-03-a")
import time; print("CAPTURE_HOLD", flush=True); time.sleep(20)
