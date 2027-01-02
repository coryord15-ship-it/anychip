# videogen-rehearsal-4.py -- keeper run: working flags, Corys black truck towing on the PC.
# Starts the portable ComfyUI server (loopback only), submits the official
# Wan 2.2 TI2V-5B workflow (text-to-video, 832x480, 49 frames), waits for the
# render, verifies the mp4, copies it into this script's folder (Dropbox-synced)
# so Joe can fetch it, then stops the server it started. Nothing else touched.
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import urllib.error

START = time.time()
ROOT = r"D:\videogen"
PORTABLE_DIR = os.path.join(ROOT, "ComfyUI_windows_portable")
COMFY = os.path.join(PORTABLE_DIR, "ComfyUI")
EMBED_PY = os.path.join(PORTABLE_DIR, "python_embeded", "python.exe")
LOG_DIR = os.path.join(ROOT, "logs")
SERVER_LOG = os.path.join(LOG_DIR, "comfy-server-4.log")
BASE = "http://127.0.0.1:8188"
HERE = os.path.dirname(os.path.abspath(__file__))

GRAPH = json.loads("{\"37\": {\"class_type\": \"UNETLoader\", \"inputs\": {\"unet_name\": \"wan2.2_ti2v_5B_fp16.safetensors\", \"weight_dtype\": \"default\"}}, \"48\": {\"class_type\": \"ModelSamplingSD3\", \"inputs\": {\"model\": [\"37\", 0], \"shift\": 8.0}}, \"38\": {\"class_type\": \"CLIPLoader\", \"inputs\": {\"clip_name\": \"umt5_xxl_fp8_e4m3fn_scaled.safetensors\", \"type\": \"wan\", \"device\": \"default\"}}, \"6\": {\"class_type\": \"CLIPTextEncode\", \"inputs\": {\"clip\": [\"38\", 0], \"text\": \"Photorealistic video: a black pickup truck towing a small white refrigerated trailer behind it on a tow hitch, the trailer rolling on its own wheels, drives slowly across a restaurant parking lot at golden hour, camera tracking smoothly from the side, warm sunlight, clear gentle motion.\"}}, \"7\": {\"class_type\": \"CLIPTextEncode\", \"inputs\": {\"clip\": [\"38\", 0], \"text\": \"\\u8272\\u8c03\\u8273\\u4e3d\\uff0c\\u8fc7\\u66dd\\uff0c\\u9759\\u6001\\uff0c\\u7ec6\\u8282\\u6a21\\u7cca\\u4e0d\\u6e05\\uff0c\\u5b57\\u5e55\\uff0c\\u98ce\\u683c\\uff0c\\u4f5c\\u54c1\\uff0c\\u753b\\u4f5c\\uff0c\\u753b\\u9762\\uff0c\\u9759\\u6b62\\uff0c\\u6574\\u4f53\\u53d1\\u7070\\uff0c\\u6700\\u5dee\\u8d28\\u91cf\\uff0c\\u4f4e\\u8d28\\u91cf\\uff0cJPEG\\u538b\\u7f29\\u6b8b\\u7559\\uff0c\\u4e11\\u964b\\u7684\\uff0c\\u6b8b\\u7f3a\\u7684\\uff0c\\u591a\\u4f59\\u7684\\u624b\\u6307\\uff0c\\u753b\\u5f97\\u4e0d\\u597d\\u7684\\u624b\\u90e8\\uff0c\\u753b\\u5f97\\u4e0d\\u597d\\u7684\\u8138\\u90e8\\uff0c\\u7578\\u5f62\\u7684\\uff0c\\u6bc1\\u5bb9\\u7684\\uff0c\\u5f62\\u6001\\u7578\\u5f62\\u7684\\u80a2\\u4f53\\uff0c\\u624b\\u6307\\u878d\\u5408\\uff0c\\u9759\\u6b62\\u4e0d\\u52a8\\u7684\\u753b\\u9762\\uff0c\\u6742\\u4e71\\u7684\\u80cc\\u666f\\uff0c\\u4e09\\u6761\\u817f\\uff0c\\u80cc\\u666f\\u4eba\\u5f88\\u591a\\uff0c\\u5012\\u7740\\u8d70\"}}, \"39\": {\"class_type\": \"VAELoader\", \"inputs\": {\"vae_name\": \"wan2.2_vae.safetensors\"}}, \"55\": {\"class_type\": \"Wan22ImageToVideoLatent\", \"inputs\": {\"vae\": [\"39\", 0], \"width\": 832, \"height\": 480, \"length\": 49, \"batch_size\": 1}}, \"3\": {\"class_type\": \"KSampler\", \"inputs\": {\"model\": [\"48\", 0], \"seed\": 42, \"steps\": 20, \"cfg\": 5.0, \"sampler_name\": \"uni_pc\", \"scheduler\": \"simple\", \"positive\": [\"6\", 0], \"negative\": [\"7\", 0], \"latent_image\": [\"55\", 0], \"denoise\": 1.0}}, \"8\": {\"class_type\": \"VAEDecode\", \"inputs\": {\"samples\": [\"3\", 0], \"vae\": [\"39\", 0]}}, \"57\": {\"class_type\": \"CreateVideo\", \"inputs\": {\"images\": [\"8\", 0], \"fps\": 24.0}}, \"58\": {\"class_type\": \"SaveVideo\", \"inputs\": {\"video\": [\"57\", 0], \"filename_prefix\": \"video/rehearsal4\", \"format\": \"auto\", \"codec\": \"auto\"}}}")


def log(msg):
    print(msg, flush=True)


def free_ram_gb():
    class MS(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    ms = MS()
    ms.dwLength = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
    return ms.ullAvailPhys / 1e9


def http_json(url, data=None, timeout=30):
    req = urllib.request.Request(url)
    body = None
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, data=body, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


server = None


def fail(msg):
    log("REHEARSAL FAIL: %s" % msg)
    if os.path.isfile(SERVER_LOG):
        try:
            with open(SERVER_LOG, "r", encoding="utf-8", errors="replace") as f:
                tail = f.read()[-2000:]
            log("--- server log tail ---\n%s\n--- end tail ---" % tail)
        except OSError:
            pass
    stop_server()
    log("=== REHEARSAL DONE (FAILED) in %.1f s ===" % (time.time() - START))
    sys.exit(1)


def stop_server():
    global server
    if server is not None and server.poll() is None:
        try:
            server.terminate()
            server.wait(timeout=30)
        except Exception:
            try:
                server.kill()
            except Exception:
                pass
    server = None


log("=== VIDEOGEN REHEARSAL 4: Wan 2.2 TI2V-5B text-to-video ===")
if not os.path.isfile(EMBED_PY):
    fail("embedded python missing: %s" % EMBED_PY)
for model in (r"models\diffusion_models\wan2.2_ti2v_5B_fp16.safetensors",
              r"models\text_encoders\umt5_xxl_fp8_e4m3fn_scaled.safetensors",
              r"models\vae\wan2.2_vae.safetensors"):
    if not os.path.isfile(os.path.join(COMFY, model)):
        fail("model file missing: %s" % model)

# clean-machine gate (RAM leg; nothing else is running on the PC at this hour)
ram = free_ram_gb()
log("gate: free RAM %.1f GB" % ram)
if ram < 8.0:
    fail("clean-machine gate: free RAM %.1f GB is under the 8 GB bar" % ram)

# port pre-flight: never talk to an orphaned server from an earlier run
try:
    http_json(BASE + "/system_stats", timeout=5)
    fail("port 8188 already answers before we start -- an earlier ComfyUI may still be running; refusing to submit to a server we did not start")
except Exception:
    pass

os.makedirs(LOG_DIR, exist_ok=True)
log("starting ComfyUI server (loopback, reserve-vram 3) ...")
try:
    logf = open(SERVER_LOG, "w", encoding="utf-8", errors="replace")
    server = subprocess.Popen(
        [EMBED_PY, "-B", "-s", "main.py", "--listen", "127.0.0.1", "--port", "8188",
         "--reserve-vram", "3", "--disable-smart-memory", "--disable-pinned-memory", "--use-split-cross-attention"],
        cwd=COMFY, stdout=logf, stderr=subprocess.STDOUT)
except Exception as e:
    fail("could not start server: %s" % e)

# wait for the server to answer
deadline = time.time() + 300
up = False
while time.time() < deadline:
    if server.poll() is not None:
        fail("server exited early with code %s" % server.returncode)
    try:
        stats = http_json(BASE + "/system_stats", timeout=10)
        up = True
        devs = stats.get("devices", [])
        if devs:
            log("server up; device: %s" % devs[0].get("name"))
        break
    except Exception:
        time.sleep(5)
if not up:
    fail("server did not answer on %s within 300 s" % BASE)

# submit the workflow
try:
    resp = http_json(BASE + "/prompt", data={"prompt": GRAPH}, timeout=60)
except urllib.error.HTTPError as e:
    fail("prompt rejected HTTP %d: %s" % (e.code, e.read().decode("utf-8", "replace")[-800:]))
except Exception as e:
    fail("prompt submit error: %s" % e)
prompt_id = resp.get("prompt_id")
if not prompt_id:
    fail("no prompt_id in response: %s" % resp)
if resp.get("node_errors"):
    fail("prompt accepted but has node errors: %s" % json.dumps(resp["node_errors"])[:800])
log("submitted prompt_id %s; generating ..." % prompt_id)

# poll history
deadline = time.time() + 3600
entry = None
last_note = 0.0
while time.time() < deadline:
    if server.poll() is not None:
        fail("server died during generation, exit %s" % server.returncode)
    try:
        hist = http_json(BASE + "/history/" + prompt_id, timeout=15)
    except Exception:
        hist = {}
    if prompt_id in hist:
        entry = hist[prompt_id]
        break
    if time.time() - last_note >= 60:
        last_note = time.time()
        log("  still generating, %.0f s elapsed" % (time.time() - START))
    time.sleep(10)
if entry is None:
    fail("generation did not finish within 3600 s")

status = entry.get("status", {})
if status.get("status_str") != "success":
    fail("generation status: %s | messages: %s" % (status.get("status_str"), status.get("messages")))

# find the saved video
try:
    found = []
    for node_out in entry.get("outputs", {}).values():
        for key in ("gifs", "videos", "images"):
            for item in node_out.get(key, []):
                if isinstance(item, dict) and (item.get("filename") or "").lower().endswith(".mp4"):
                    p = os.path.join(COMFY, "output", item.get("subfolder") or "", item["filename"])
                    found.append(p)
except Exception as e:
    fail("could not read generation outputs: %s" % e)
if not found:
    fail("no mp4 in generation outputs: %s" % json.dumps(entry.get("outputs", {}))[:500])
src = None
for p in found:
    if os.path.isfile(p):
        src = p
        break
if src is None:
    fail("history lists mp4(s) %s but none exists on disk under the output folder" % found)
size = os.path.getsize(src)
log("generated: %s (%.2f MB)" % (src, size / 1e6))
if size < 10000:
    fail("output mp4 suspiciously small: %d bytes" % size)

dest = os.path.join(HERE, "rehearsal4-output.mp4")
try:
    shutil.copyfile(src, dest)
    log("copied to synced folder: %s (%.2f MB)" % (dest, os.path.getsize(dest) / 1e6))
except Exception as e:
    fail("could not copy output to synced folder: %s" % e)

stop_server()
log("REHEARSAL OK: first clip generated on the PC and copied out")
log("=== REHEARSAL DONE in %.1f s ===" % (time.time() - START))
