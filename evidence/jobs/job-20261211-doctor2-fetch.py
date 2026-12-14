import subprocess
def run(cmd, timeout=60):
    try:
        p = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (p.stdout + p.stderr).strip()
    except Exception as e:
        return f"ERR {e}"
print("DOCTOR_DIR:", run("ls -la /home/user/tools/rocm-doctor/ | head -20"), flush=True)
print("DOCTOR_JSON_TAIL:", flush=True)
print(run("tail -c 6000 /home/user/tools/rocm-doctor/doctor-20261211.json"), flush=True)
print("QTIP:", run("curl -s --max-time 5 http://127.0.0.1:8080/health"), flush=True)
print("DONE_FETCH", flush=True)
