# scene4-render-b.py -- UNSOUNDED TEST SCENE 4 "THE SHIRT": animate clips 5,6,7,8
# on the PC with the proven Wan 2.2 14B I2V route. PRIVATE TESTING ONLY.
#
# PACKAGE: this script + keyframe-clipN.png files must sit in the SAME
# folder (this Joe Link job folder, Dropbox-synced). The script waits for
# each keyframe PNG to reach its exact expected byte size (proof Dropbox
# sync finished) before starting.
#
# RUN: a FRESH portable ComfyUI server process per clip (loopback only,
# DEFAULT smart memory + --use-pytorch-cross-attention -- the proven 14B
# launch set; a long-lived server breaks after panel 2 because smart
# memory's text-encoder reload fails on this AMD stack). Per clip it
# copies the PNG into ComfyUI/input, submits the official Wan 2.2 14B
# I2V two-stage workflow (fp8 high+low pair, 20 steps split 10/10,
# cfg 3.5, euler/simple, ModelSamplingSD3 shift 5.0) at 816x544 -- the
# keyframes' exact 3:2 aspect at the proven 832x480-class pixel count.
# NOTE: 1920x1280 was tried first (job 20261205-014803) and BOTH test
# clips died at the first KSampler: HIP out of memory (5.19 GiB alloc)
# and HIP invalid argument in the quantized weight move. The 16 GB card
# cannot run this graph at 1080p-class resolution with DEFAULT smart
# memory; 816x544 (0.44 Mpx vs the proven 0.40 Mpx) is the fallback that
# stays inside the proven envelope. Assembly upscales to 1920x1080.
# Frame counts are the 4n+1 counts from the measured timing sheet,
# CreateVideo 16 fps, plain VAEDecode (whole window in one chunk --
# tiled decode pulses on Wan's causal VAE). A clip whose output
# mp4 already exists in this folder is skipped (resume). A clip that
# fails is logged and SKIPPED -- the job never aborts over one clip.
# Progress is appended to scene4b-status.txt in this folder. At the end the
# server log is copied here and Dropbox.exe is started if not running so
# outputs sync back. No installs, no autostart changes, nothing outside
# D:\videogen and this folder is touched. No file is ever deleted.
import copy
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
SERVER_LOG = os.path.join(LOG_DIR, "comfy-server-scene4-render-b.log")
BASE = "http://127.0.0.1:8188"
HERE = os.path.dirname(os.path.abspath(__file__))
STATUS_FILE = os.path.join(HERE, "scene4b-status.txt")
INPUT_WAIT_S = 600          # max wait for keyframe PNGs to finish syncing
SERVER_WAIT_S = 300         # max wait for ComfyUI to answer after a start
MIN_MP4_BYTES = 10000
WIDTH = 816
HEIGHT = 544

# (clip number, keyframe PNG in this folder, exact size, frames (4n+1),
#  per-clip timeout s, seed, I2V prompt from Q-tip's shot list)
CLIPS = [
    (5, "keyframe-clip5.png", 2767436, 73, 1000, 4205, "The cleric pulls the child's shirt up over his head and settles it as a new hood; the sleeves hang far too short at his wrists and the neckline sits high and tight on his skull. He adjusts it once with both hands, precise and ceremonial, then folds his hands in his lap. In soft foreground blur, the girl watches, hand near her mouth, tail curling around her ankle. Firelight flickers over the borrowed cloth, embers drift upward, moths cross the frame edge. Locked-off camera, no shake."),
    (6, "keyframe-clip6.png", 3596829, 73, 1000, 4206, 'A stick skewer holds a blackened, half-raw bundle of stolen vegetables and something with too many bones; the cleric turns it slowly while the girl pokes it with a twig. A fat of dripping grease hits the coals and flares up bright orange, both figures leaning back a half-second from the flash, then settling. Smoke rolls across lens level, sparks spiral up, firelight strobes on their cropped faces. Locked-off camera, no shake.'),
    (7, "keyframe-clip7.png", 3111160, 133, 1900, 4207, "The cleric's head lowers slightly as he speaks in a low, even voice, eyes fixed on the dying coals rather than the girl; his hand stops turning the skewer mid-motion. A long exhale moves the borrowed shirt-hood at the temples. Beside him the small thief's eyelids grow heavy, her chin dropping toward her chest. Firelight dims to red-orange, embers gutter out one by one, cool blue night closes in from frame edges. Slow smooth arc move only -- no shake."),
    (8, "keyframe-clip8.png", 2890156, 65, 900, 4208, "The cleric keeps talking to no one, sermon continuing wordlessly; the girl's head drops fully onto her folded arms mid-sentence and she sleeps, mouth open, tail draped over her own bare feet. He pauses, listens to nothing, then draws his heavy travel cloak off his shoulders and lays it over her without breaking his rhythm of speech, tucking one edge under her chin with two fingers. Fire burns low, last sparks rise, mist creeps across the ground, treeline still. Locked-off camera, no shake."),
]

GRAPH = json.loads('{"1": {"class_type": "CLIPLoader", "inputs": {"clip_name": "umt5_xxl_fp8_e4m3fn_scaled.safetensors", "device": "default", "type": "wan"}}, "10": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}}, "11": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["10", 0], "shift": 5.0}}, "12": {"class_type": "KSamplerAdvanced", "inputs": {"add_noise": "disable", "cfg": 3.5, "end_at_step": 20, "latent_image": ["9", 0], "model": ["11", 0], "negative": ["6", 1], "noise_seed": 0, "positive": ["6", 0], "return_with_leftover_noise": "disable", "sampler_name": "euler", "scheduler": "simple", "start_at_step": 10, "steps": 20}}, "13": {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["4", 0]}}, "14": {"class_type": "CreateVideo", "inputs": {"fps": 16.0, "images": ["13", 0]}}, "15": {"class_type": "SaveVideo", "inputs": {"codec": "auto", "filename_prefix": "video/i2v14b_proof", "format": "auto", "video": ["14", 0]}}, "2": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": "The black pickup truck towing the white refrigerated trailer drives slowly forward across the parking lot, wheels turning, camera tracking smoothly from the side, warm golden-hour light, gentle realistic motion."}}, "3": {"class_type": "CLIPTextEncode", "inputs": {"clip": ["1", 0], "text": "\\u8272\\u8c03\\u8273\\u4e3d\\uff0c\\u8fc7\\u66dd\\uff0c\\u9759\\u6001\\uff0c\\u7ec6\\u8282\\u6a21\\u7cca\\u4e0d\\u6e05\\uff0c\\u5b57\\u5e55\\uff0c\\u98ce\\u683c\\uff0c\\u4f5c\\u54c1\\uff0c\\u753b\\u4f5c\\uff0c\\u753b\\u9762\\uff0c\\u9759\\u6b62\\uff0c\\u6574\\u4f53\\u53d1\\u7070\\uff0c\\u6700\\u5dee\\u8d28\\u91cf\\uff0c\\u4f4e\\u8d28\\u91cf\\uff0cJPEG\\u538b\\u7f29\\u6b8b\\u7559\\uff0c\\u4e11\\u964b\\u7684\\uff0c\\u6b8b\\u7f3a\\u7684\\uff0c\\u591a\\u4f59\\u7684\\u624b\\u6307\\uff0c\\u753b\\u5f97\\u4e0d\\u597d\\u7684\\u624b\\u90e8\\uff0c\\u753b\\u5f97\\u4e0d\\u597d\\u7684\\u8138\\u90e8\\uff0c\\u7578\\u5f62\\u7684\\uff0c\\u6bc1\\u5bb9\\u7684\\uff0c\\u5f62\\u6001\\u7578\\u5f62\\u7684\\u80a2\\u4f53\\uff0c\\u624b\\u6307\\u878d\\u5408\\uff0c\\u9759\\u6b62\\u4e0d\\u52a8\\u7684\\u753b\\u9762\\uff0c\\u6742\\u4e71\\u7684\\u80cc\\u666f\\uff0c\\u4e09\\u6761\\u817f\\uff0c\\u80cc\\u666f\\u4eba\\u5f88\\u591a\\uff0c\\u5012\\u7740\\u8d70"}}, "4": {"class_type": "VAELoader", "inputs": {"vae_name": "wan_2.1_vae.safetensors"}}, "5": {"class_type": "LoadImage", "inputs": {"image": "panel1.png"}}, "6": {"class_type": "WanImageToVideo", "inputs": {"batch_size": 1, "height": 480, "length": 49, "negative": ["3", 0], "positive": ["2", 0], "start_image": ["5", 0], "vae": ["4", 0], "width": 832}}, "7": {"class_type": "UNETLoader", "inputs": {"unet_name": "wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors", "weight_dtype": "default"}}, "8": {"class_type": "ModelSamplingSD3", "inputs": {"model": ["7", 0], "shift": 5.0}}, "9": {"class_type": "KSamplerAdvanced", "inputs": {"add_noise": "enable", "cfg": 3.5, "end_at_step": 10, "latent_image": ["6", 2], "model": ["8", 0], "negative": ["6", 1], "noise_seed": 42, "positive": ["6", 0], "return_with_leftover_noise": "enable", "sampler_name": "euler", "scheduler": "simple", "start_at_step": 0, "steps": 20}}}')


def log(msg):
    line = "[%8.1f s] %s" % (time.time() - START, msg)
    print(line, flush=True)
    try:
        with open(STATUS_FILE, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")
    except OSError:
        pass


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


def start_server():
    """Start ComfyUI with the proven 14B launch set; True if it answers."""
    global server
    stop_server()
    os.makedirs(LOG_DIR, exist_ok=True)
    try:
        logf = open(SERVER_LOG, "a", encoding="utf-8", errors="replace")
        server = subprocess.Popen(
            [EMBED_PY, "-B", "-s", "main.py", "--listen", "127.0.0.1", "--port", "8188",
             "--use-pytorch-cross-attention"],
            cwd=COMFY, stdout=logf, stderr=subprocess.STDOUT)
    except Exception as e:
        log("could not start server: %s" % e)
        return False
    deadline = time.time() + SERVER_WAIT_S
    while time.time() < deadline:
        if server.poll() is not None:
            log("server exited early with code %s" % server.returncode)
            return False
        try:
            stats = http_json(BASE + "/system_stats", timeout=10)
            devs = stats.get("devices", [])
            if devs:
                log("server up; device: %s" % devs[0].get("name"))
            else:
                log("server up")
            return True
        except Exception:
            time.sleep(5)
    log("server did not answer on %s within %d s" % (BASE, SERVER_WAIT_S))
    return False


def server_alive():
    if server is None or server.poll() is not None:
        return False
    try:
        http_json(BASE + "/system_stats", timeout=10)
        return True
    except Exception:
        return False


def die(msg):
    log("SCENE4 FAIL (preflight): %s" % msg)
    stop_server()
    log("=== SCENE4 DONE (FAILED PREFLIGHT) in %.1f s ===" % (time.time() - START))
    sys.exit(1)


def ensure_dropbox_running():
    """Outputs sit in a Dropbox folder; make sure Dropbox is awake to
    sync them back. Best-effort only -- never fails the job."""
    try:
        out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq Dropbox.exe"],
                             capture_output=True, text=True, timeout=30).stdout
        if "Dropbox.exe" in out:
            log("dropbox: already running")
            return
    except Exception as e:
        log("dropbox: tasklist check failed (%s); will try to start it anyway" % e)
    candidates = [
        os.path.expandvars(r"%LOCALAPPDATA%\Dropbox\Client\Dropbox.exe"),
        r"C:\Program Files (x86)\Dropbox\Client\Dropbox.exe",
        r"C:\Program Files\Dropbox\Client\Dropbox.exe",
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                subprocess.Popen([path])
                log("dropbox: started %s" % path)
                return
            except Exception as e:
                log("dropbox: could not start %s: %s" % (path, e))
    log("dropbox: executable not found in the usual places; outputs wait in this folder until Dropbox next runs")


def run_clip(num, fname, frames, timeout_s, seed, prompt):
    """Animate one clip. Returns (ok, note). Never raises."""
    tag = "clip %d" % num
    try:
        if not server_alive():
            return False, "server not answering (no in-clip restart: keeps the job inside its time budget; the clip can be re-run by resubmitting the job, which skips finished clips)"
        src_png = os.path.join(HERE, fname)
        input_name = "scene4_clip_%d.png" % num
        dest_png = os.path.join(COMFY, "input", input_name)
        os.makedirs(os.path.dirname(dest_png), exist_ok=True)
        shutil.copyfile(src_png, dest_png)
        if os.path.getsize(dest_png) != os.path.getsize(src_png):
            return False, "input copy size mismatch"
        graph = copy.deepcopy(GRAPH)
        graph["2"]["inputs"]["text"] = prompt
        graph["5"]["inputs"]["image"] = input_name
        graph["6"]["inputs"]["width"] = WIDTH
        graph["6"]["inputs"]["height"] = HEIGHT
        graph["6"]["inputs"]["length"] = frames
        graph["9"]["inputs"]["noise_seed"] = seed
        graph["15"]["inputs"]["filename_prefix"] = "video/scene4_clip_%d" % num
        try:
            resp = http_json(BASE + "/prompt", data={"prompt": graph}, timeout=60)
        except urllib.error.HTTPError as e:
            return False, "prompt rejected HTTP %d: %s" % (e.code, e.read().decode("utf-8", "replace")[-500:])
        prompt_id = resp.get("prompt_id")
        if not prompt_id:
            return False, "no prompt_id in response: %s" % str(resp)[:300]
        if resp.get("node_errors"):
            return False, "node errors: %s" % json.dumps(resp["node_errors"])[:500]
        log("%s: submitted prompt_id %s (%d frames, seed %d); generating ..." % (tag, prompt_id, frames, seed))
        p_start = time.time()
        entry = None
        last_note = 0.0
        while time.time() - p_start < timeout_s:
            if server is not None and server.poll() is not None:
                return False, "server died during generation, exit %s" % server.returncode
            try:
                hist = http_json(BASE + "/history/" + prompt_id, timeout=15)
            except Exception:
                hist = {}
            if prompt_id in hist:
                entry = hist[prompt_id]
                break
            if time.time() - last_note >= 120:
                last_note = time.time()
                log("%s: still generating, %.0f s in" % (tag, time.time() - p_start))
            time.sleep(10)
        if entry is None:
            return False, "generation did not finish within %d s" % timeout_s
        status = entry.get("status", {})
        if status.get("status_str") != "success":
            return False, "generation status: %s | messages: %s" % (status.get("status_str"), str(status.get("messages"))[:500])
        found = []
        for node_out in entry.get("outputs", {}).values():
            for key in ("gifs", "videos", "images"):
                for item in node_out.get(key, []):
                    if isinstance(item, dict) and (item.get("filename") or "").lower().endswith(".mp4"):
                        found.append(os.path.join(COMFY, "output", item.get("subfolder") or "", item["filename"]))
        src_mp4 = None
        for p in found:
            if os.path.isfile(p):
                src_mp4 = p
                break
        if src_mp4 is None:
            return False, "no mp4 on disk in generation outputs: %s" % str(entry.get("outputs", {}))[:400]
        size = os.path.getsize(src_mp4)
        if size < MIN_MP4_BYTES:
            return False, "output mp4 suspiciously small: %d bytes" % size
        dest_mp4 = os.path.join(HERE, "scene4-clip-%d.mp4" % num)
        shutil.copyfile(src_mp4, dest_mp4)
        if os.path.getsize(dest_mp4) != size:
            return False, "output copy size mismatch"
        return True, "%.2f MB in %.0f s" % (size / 1e6, time.time() - p_start)
    except Exception as e:
        return False, "unexpected error: %s" % e


# ---------------------------------------------------------------- preflight
log("=== SCENE 4 scene4-render-b: Wan 2.2 14B I2V, clips 5,6,7,8, fresh server per clip ===")
if not os.path.isfile(EMBED_PY):
    die("embedded python missing: %s" % EMBED_PY)
for model in (r"models\diffusion_models\wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
              r"models\diffusion_models\wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
              r"models\text_encoders\umt5_xxl_fp8_e4m3fn_scaled.safetensors",
              r"models\vae\wan_2.1_vae.safetensors"):
    if not os.path.isfile(os.path.join(COMFY, model)):
        die("model file missing: %s" % model)

log("staging: waiting up to %d s for keyframe PNGs to sync at exact sizes ..." % INPUT_WAIT_S)
deadline = time.time() + INPUT_WAIT_S
ready = {}
while True:
    ready = {}
    for num, fname, size, _f, _t, _s, _p in CLIPS:
        p = os.path.join(HERE, fname)
        ready[num] = os.path.isfile(p) and os.path.getsize(p) == size
    if all(ready.values()):
        break
    if time.time() > deadline:
        break
    time.sleep(10)
missing = [num for num, ok in ready.items() if not ok]
if missing:
    log("staging: clips NOT at expected size after %d s (will be skipped): %s"
        % (INPUT_WAIT_S, ", ".join("%d" % n for n in missing)))
else:
    log("staging: all keyframe PNGs present at exact sizes")

ram = free_ram_gb()
log("gate: free RAM %.1f GB" % ram)
if ram < 8.0:
    die("clean-machine gate: free RAM %.1f GB is under the 8 GB bar" % ram)

try:
    http_json(BASE + "/system_stats", timeout=5)
    die("port 8188 already answers before we start -- an earlier ComfyUI may still be running; refusing to submit to a server we did not start")
except Exception:
    pass

# ---------------------------------------------------------------- run
results = {}
for num, fname, _size, frames, timeout_s, seed, prompt in CLIPS:
    if num in missing:
        results[num] = (False, "input PNG missing or wrong size at staging")
        log("clip %d: SKIP (input missing)" % num)
        continue
    out_mp4 = os.path.join(HERE, "scene4-clip-%d.mp4" % num)
    if os.path.isfile(out_mp4) and os.path.getsize(out_mp4) >= 10240:
        results[num] = (True, "already done in an earlier run (%.2f MB on disk)"
                        % (os.path.getsize(out_mp4) / 1000000.0))
        log("clip %d: SKIP (output already exists)" % num)
        continue
    log("clip %d: start (%s, %d frames)" % (num, fname, frames))
    log("clip %d: starting fresh server (loopback, DEFAULT smart memory, SDPA attention) ..." % num)
    if not start_server():
        results[num] = (False, "server failed to start")
        log("clip %d: FAILED (server failed to start; see %s)" % (num, SERVER_LOG))
        stop_server()
        continue
    ok, note = run_clip(num, fname, frames, timeout_s, seed, prompt)
    results[num] = (ok, note)
    log("clip %d: %s (%s)" % (num, "DONE" if ok else "FAILED", note))
    stop_server()
    time.sleep(5)
try:
    shutil.copyfile(SERVER_LOG, os.path.join(HERE, "scene4-render-b-server.log"))
    log("server log copied to this folder")
except Exception as e:
    log("could not copy server log: %s" % e)

ensure_dropbox_running()

done = [n for n, (ok, _note) in sorted(results.items()) if ok]
failed = [(n, note) for n, (ok, note) in sorted(results.items()) if not ok]
log("=== SCENE4 scene4-render-b SUMMARY: %d/%d clips animated ===" % (len(done), len(CLIPS)))
if done:
    log("done: %s" % ", ".join("%d" % n for n in done))
for n, note in failed:
    log("not done: %d (%s)" % (n, note))
log("=== SCENE4 scene4-render-b DONE in %.1f s (%.1f min) ===" % (time.time() - START, (time.time() - START) / 60.0))
