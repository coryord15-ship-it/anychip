# Probe the dedicated gfx1010 venv (nested path the main finder never
# probed) and, if it has torch+HIP, run the 5700 XT check (n=5000) under it.
import json, os, subprocess, sys

PY = r"D:\YourProject\gpu-driver-research\windows\gfx1010-test\venv-gfx1010\Scripts\python.exe"
WORK = r"D:\tools\repro-18474"
SRC = __SRC__

def emit(kind, **kw):
    print(json.dumps({"kind": kind, **kw}), flush=True)

emit("venv_exists", path=PY, exists=os.path.exists(PY))
if os.path.exists(PY):
    probe = subprocess.run(
        [PY, "-c", "import torch, json; print(json.dumps({'v': torch.__version__, 'hip': torch.version.hip, 'devs': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}))"],
        capture_output=True, text=True, timeout=180)
    emit("venv_probe", rc=probe.returncode,
         out=(probe.stdout or "").strip().splitlines()[-2:],
         err=(probe.stderr or "").strip().splitlines()[-3:])
    if probe.returncode == 0 and '"hip": "' in (probe.stdout or "") and "null" not in (probe.stdout or "").split('"hip":')[1][:8]:
        os.makedirs(WORK, exist_ok=True)
        script = os.path.join(WORK, "repro18474_5700.py")
        with open(script, "w", encoding="utf-8") as f:
            f.write(SRC)
        p = subprocess.run([PY, script, "--mode", "check", "--n", "5000"],
                           capture_output=True, text=True, timeout=900)
        emit("sanity5700_gfx1010venv", rc=p.returncode,
             out=(p.stdout or "").strip().splitlines()[-8:],
             err=(p.stderr or "").strip().splitlines()[-4:])
print("PROGRESS label=sanity5700b done=1 total=1 value=done", flush=True)
