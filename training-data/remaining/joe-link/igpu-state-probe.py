# igpu-state-probe.py -- read-only check of display adapter states.
# Answers: is the Ryzen iGPU enabled or disabled in Device Manager right now,
# and how many GPU devices does the ROCm torch in the ComfyUI portable see?
# Writes nothing except stdout.
import json
import os
import subprocess
import time

START = time.time()
EMBED_PY = r"D:\videogen\ComfyUI_windows_portable\python_embeded\python.exe"
COMFY = r"D:\videogen\ComfyUI_windows_portable\ComfyUI"


def log(msg):
    print(msg, flush=True)


log("=== IGPU STATE PROBE ===")

# --- Windows display adapters via CIM (read-only) ---
ps = (
    "Get-CimInstance Win32_VideoController | "
    "Select-Object Name, Status, ConfigManagerErrorCode, "
    "CurrentHorizontalResolution, CurrentVerticalResolution, DriverVersion | "
    "ConvertTo-Json"
)
try:
    out = subprocess.run(["powershell.exe", "-NoProfile", "-Command", ps],
                         capture_output=True, text=True, timeout=120,
                         encoding="utf-8", errors="replace")
    if out.returncode != 0:
        log("CIM query failed rc=%d: %s" % (out.returncode, (out.stderr or "")[-300:]))
    else:
        data = json.loads(out.stdout)
        if isinstance(data, dict):
            data = [data]
        for a in data:
            log("adapter: %s | Status=%s | ConfigError=%s | res=%sx%s | driver=%s"
                % (a.get("Name"), a.get("Status"), a.get("ConfigManagerErrorCode"),
                   a.get("CurrentHorizontalResolution"), a.get("CurrentVerticalResolution"),
                   a.get("DriverVersion")))
        log("note: ConfigManagerErrorCode 22 = device disabled")
except Exception as e:
    log("CIM query error: %s" % e)

# --- what the portable's torch sees ---
probe = (
    "import torch;"
    "n=torch.cuda.device_count();"
    "print('device_count', n);"
    "[print('device', i, torch.cuda.get_device_name(i)) for i in range(n)]"
)
if os.path.isfile(EMBED_PY):
    try:
        out = subprocess.run([EMBED_PY, "-B", "-s", "-c", probe], capture_output=True, text=True,
                             timeout=180, encoding="utf-8", errors="replace", cwd=COMFY)
        for line in (out.stdout or "").strip().splitlines():
            log("torch: %s" % line)
        if out.returncode != 0:
            log("torch probe rc=%d: %s" % (out.returncode, (out.stderr or "")[-300:]))
    except Exception as e:
        log("torch probe error: %s" % e)
else:
    log("embedded python missing: %s" % EMBED_PY)

log("=== PROBE DONE in %.1f s ===" % (time.time() - START))
