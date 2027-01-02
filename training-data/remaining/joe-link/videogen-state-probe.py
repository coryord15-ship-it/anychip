# videogen-state-probe.py -- read-only inventory for the PC video-generation setup.
# Checks: existing ComfyUI installs, disk space, ROCm torch venv, ffmpeg leftovers.
# Writes NOTHING except stdout. Scoped searches only (plausible roots, no drive walks).
import os
import shutil
import subprocess
import sys
import time

START = time.time()


def log(msg):
    print(msg, flush=True)


def dir_size(path, cap_seconds=30):
    total = 0
    deadline = time.time() + cap_seconds
    for root, dirs, files in os.walk(path):
        for f in files:
            try:
                total += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
        if time.time() > deadline:
            return total, True
    return total, False


def list_models(comfy_root):
    try:
        model_dir = os.path.join(comfy_root, "models")
        if not os.path.isdir(model_dir):
            log("  models dir: MISSING")
            return
        for sub in sorted(os.listdir(model_dir)):
            sub_path = os.path.join(model_dir, sub)
            if not os.path.isdir(sub_path):
                continue
            entries = []
            for f in sorted(os.listdir(sub_path)):
                fp = os.path.join(sub_path, f)
                try:
                    if os.path.isfile(fp):
                        entries.append("%s (%.2f GB)" % (f, os.path.getsize(fp) / 1e9))
                except OSError:
                    pass
            if entries:
                log("  models/%s: %s" % (sub, "; ".join(entries)))
            else:
                log("  models/%s: (empty)" % sub)
    except OSError as e:
        log("  models listing failed: %s" % e)


log("=== VIDEOGEN STATE PROBE ===")
log("python: %s" % sys.version.split()[0])

# --- disk space ---
for drive in ("C:\\", "D:\\", "E:\\"):
    if os.path.exists(drive):
        total, used, free = shutil.disk_usage(drive)
        log("disk %s free %.1f GB of %.1f GB" % (drive, free / 1e9, total / 1e9))

# --- ComfyUI candidates: exact paths first ---
candidates = [
    r"C:\ComfyUI",
    r"C:\ComfyUI_windows_portable",
    r"D:\ComfyUI",
    r"D:\ComfyUI_windows_portable",
    r"D:\Joe\ComfyUI",
    r"D:\Joe\ComfyUI_windows_portable",
    os.path.expanduser(r"~\ComfyUI"),
    os.path.expanduser(r"~\ComfyUI_windows_portable"),
    os.path.expanduser(r"~\Documents\ComfyUI"),
]
found = []
for c in candidates:
    if os.path.isdir(c):
        found.append(c)

# --- scoped top-level scan for other comfy folders ---
for root in (r"C:\\", r"D:\\", r"D:\Joe"):
    if os.path.isdir(root):
        try:
            for name in os.listdir(root):
                if "comfy" in name.lower():
                    p = os.path.join(root, name)
                    if os.path.isdir(p) and p not in found:
                        found.append(p)
        except OSError as e:
            log("scan %s failed: %s" % (root, e))

if not found:
    log("ComfyUI: NOT FOUND in candidate paths or top-level scan")
for c in found:
    size, capped = dir_size(c)
    log("ComfyUI FOUND: %s -- %.1f GB%s" % (c, size / 1e9, " (walk capped)" if capped else ""))
    list_models(c)
    # portable builds carry their own python
    for py in (os.path.join(c, "python_embeded", "python.exe"),
               os.path.join(c, "venv", "Scripts", "python.exe")):
        if os.path.isfile(py):
            log("  bundled python: %s" % py)

# --- ROCm torch venv candidates ---
venv_candidates = [
    r"D:\Joe\venv-rocm10",
    r"D:\venv-rocm10",
    r"D:\Joe\venvs\venv-rocm10",
    os.path.expanduser(r"~\venv-rocm10"),
]
venv_found = None
for v in venv_candidates:
    py = os.path.join(v, "Scripts", "python.exe")
    if os.path.isfile(py):
        venv_found = py
        log("venv-rocm10 FOUND: %s" % v)
        break
if venv_found is None:
    log("venv-rocm10: not found in candidate paths")
else:
    probe = (
        "import torch;"
        "print('torch', torch.__version__);"
        "print('cuda_avail', torch.cuda.is_available());"
        "print('device', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none');"
        "print('vram_gb', round(torch.cuda.get_device_properties(0).total_memory/1e9,2) if torch.cuda.is_available() else 0)"
    )
    try:
        out = subprocess.run([venv_found, "-B", "-c", probe], capture_output=True, text=True,
                             timeout=120, encoding="utf-8", errors="replace")
        for line in (out.stdout or "").strip().splitlines():
            log("  venv torch: %s" % line)
        if out.returncode != 0:
            log("  venv torch probe FAILED rc=%d: %s" % (out.returncode, (out.stderr or "")[-400:]))
    except Exception as e:
        log("  venv torch probe ERROR: %s" % e)

# --- ffmpeg leftovers in the agent folder (this script's neighborhood) ---
here = os.path.dirname(os.path.abspath(__file__))
for root in (here, os.path.dirname(here)):
    try:
        exes = [f for f in os.listdir(root) if f.lower().endswith(".exe")]
        if exes:
            log("exes in %s: %s" % (root, ", ".join(sorted(exes))))
    except OSError:
        pass

log("=== PROBE DONE in %.1f s ===" % (time.time() - START))
