# videogen-logprobe-1.py -- read-only: mine the rehearsal-2 server log for
# attention-backend lines and check whether the embedded torch ships
# AOTriton kernel images. Writes nothing.
import os

LOG = r"D:\videogen\logs\comfy-server-2.log"
TORCH_LIB = r"D:\videogen\ComfyUI_windows_portable\python_embeded\Lib\site-packages\torch\lib"
KEYS = ("attention", "aotriton", "using", "device:", "arch", "rocm",
        "vram", "dtype", "vae", "loaded", "warning", "error")


def log(msg):
    print(msg, flush=True)


log("=== VIDEOGEN LOG PROBE ===")
if os.path.isfile(LOG):
    log("log size: %d bytes" % os.path.getsize(LOG))
    hits = 0
    with open(LOG, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            low = line.lower()
            if any(k in low for k in KEYS):
                log("LOG| " + line.rstrip()[:300])
                hits += 1
                if hits >= 120:
                    log("... (hit cap)")
                    break
    if hits == 0:
        log("no keyword lines found")
else:
    log("log not found: %s" % LOG)

log("--- aotriton check ---")
if os.path.isdir(TORCH_LIB):
    names = os.listdir(TORCH_LIB)
    ao = [n for n in names if "aotriton" in n.lower()]
    log("torch lib aotriton entries: %s" % (ao if ao else "NONE"))
    img = os.path.join(TORCH_LIB, "aotriton.images")
    log("aotriton.images dir exists: %s" % os.path.isdir(img))
    if os.path.isdir(img):
        try:
            log("aotriton.images entries: %d" % len(os.listdir(img)))
        except Exception as e:
            log("list error: %s" % e)
else:
    log("torch lib dir not found: %s" % TORCH_LIB)
log("=== PROBE DONE ===")
