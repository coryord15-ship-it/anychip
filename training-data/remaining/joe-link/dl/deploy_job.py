import base64, json, os, subprocess, time

def run(cmd, timeout=60):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return (r.stdout + r.stderr).strip()
    except Exception as e:
        return f"ERR {e}"

print("PROGRESS label=deploy done=0 total=4 value=write-files", flush=True)
base = os.path.expanduser("~/joe-link-dlm")
os.makedirs(base, exist_ok=True)
src = base64.b64decode("TRAINING_PAYLOAD payloads/bb3a072ad7ffa4dc.b64.txt")
with open(os.path.join(base, "joe_link_dlm.py"), "wb") as f:
    f.write(src)
with open(os.path.join(base, "dlm_config.json"), "w") as f:
    f.write('{"root": "/mnt/nvme-stage", "port": 8798}\n')
with open(os.path.join(base, "start_dlm.sh"), "w") as f:
    f.write('#!/bin/bash\n# Manual start/stop for the download manager if the service is down.\n#   start_dlm.sh        start via systemd user service\n#   start_dlm.sh stop   stop it\nif [ "$1" = "stop" ]; then\n  systemctl --user stop joe-link-dlm.service\nelse\n  systemctl --user start joe-link-dlm.service\n  systemctl --user --no-pager status joe-link-dlm.service | head -5\nfi\n')
os.chmod(os.path.join(base, "start_dlm.sh"), 0o755)
print("daemon bytes:", len(src), flush=True)
import py_compile
py_compile.compile(os.path.join(base, "joe_link_dlm.py"), doraise=True)
print("py_compile OK", flush=True)

print("PROGRESS label=deploy done=1 total=4 value=systemd-unit", flush=True)
unit_dir = os.path.expanduser("~/.config/systemd/user")
os.makedirs(unit_dir, exist_ok=True)
with open(os.path.join(unit_dir, "joe-link-dlm.service"), "w") as f:
    f.write('[Unit]\nDescription=Joe Link download manager (resumable, cross-OS)\nAfter=network-online.target\n\n[Service]\nExecStart=/usr/bin/python3 ~/joe-link-dlm/joe_link_dlm.py\nWorkingDirectory=~/joe-link-dlm\nRestart=on-failure\nRestartSec=5\n\n[Install]\nWantedBy=default.target\n')
print(run("systemctl --user daemon-reload"), flush=True)

print("PROGRESS label=deploy done=2 total=4 value=enable-start", flush=True)
print(run("systemctl --user enable --now joe-link-dlm.service", timeout=90), flush=True)
time.sleep(3)
print("is-active:", run("systemctl --user is-active joe-link-dlm.service"), flush=True)

print("PROGRESS label=deploy done=3 total=4 value=verify", flush=True)
ok = False
for i in range(10):
    out = run("curl -s --max-time 5 http://127.0.0.1:8798/ping")
    if out:
        print("PING:", out, flush=True)
        ok = True
        break
    time.sleep(2)
if not ok:
    print("service log tail:", flush=True)
    print(run("journalctl --user -u joe-link-dlm.service -n 30 --no-pager"), flush=True)
    print("trying nohup fallback...", flush=True)
    print(run("cd ~/joe-link-dlm && nohup python3 joe_link_dlm.py >> dlm.out 2>&1 & sleep 3; curl -s --max-time 5 http://127.0.0.1:8798/ping"), flush=True)
print("PROGRESS label=deploy done=4 total=4 value=done", flush=True)
print("DEPLOY_DONE", flush=True)
