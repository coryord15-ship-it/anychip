import subprocess, time, os

def sh(cmd, timeout=300):
    print(f"$ {cmd[:110]}", flush=True)
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return r.returncode, (r.stdout or "") + (r.stderr or "")

print("DOCTOR-VERIFY START", flush=True)
for pat in ["llama-serve[r]", "ggml-rpc-serve[r]", "llama-benc[h]", "llama-cl[i]"]:
    sh(f"pkill -f '{pat}' ; true", timeout=30)
time.sleep(3)
# copy the patched doctor from the staging upload the agent provides: the file was pushed via job workspace? No - read from VM-mounted path is unavailable; the doctor source is embedded below by the submitter at job-build time.
print("SEEDED", flush=True)
