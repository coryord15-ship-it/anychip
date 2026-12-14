import subprocess, os, glob
out = subprocess.run(["bash","-c","ls -la --time-style=full-iso ~/tools/rocm-doctor/*.json ~/tools/rocm-doctor/*.zip 2>/dev/null; echo ---; find /home/user -name 'doctor-2026*.json' -newer /home/user/tools/rocm-doctor/rocm_doctor.py 2>/dev/null | head; echo ---; python3 -c \"import json; d=json.load(open('/home/user/tools/rocm-doctor/doctor-20261211.json')); print(d['smokes']['evidence'][:90]); print(d['clocks'])\""], capture_output=True, text=True)
print((out.stdout+out.stderr)[-1200:], flush=True)
print("DONE_DIAG", flush=True)
