# videogen-holdmusic-fixup2.py -- HOLD MUSIC fix-up round 2. State going
# in: panels 01-06 and 09-12 are animated and good; panel 08 was fixed by
# the seed change in fixup round 1 (2.23 MB clip); panel 07 came out
# pure black AGAIN at seed 1234 (and at seed 42 before it), while its PNG
# is a normal RGB still like every other panel -- so round 2 retries
# panel 07 with BOTH a third seed (5555) and a simplified motion prompt
# that describes the still's actual content with one slow camera move.
# Panels 13-18 have never run (the earlier jobs hit the agent's 7200 s
# cap first) and generate here at the standard seed. Identical to
# videogen-holdmusic-batch.py v2 plus the SEED_OVERRIDES mechanism from
# fixup round 1; every panel with a good mp4 uploaded into this job
# folder is skipped by the resume rule, so only 07 and 13-18 generate.
#
# PACKAGE: this script + panel-01.png .. panel-18.png must sit in the SAME
# folder (the Joe Link job folder, Dropbox-synced). The script waits for each
# panel PNG to reach its exact expected byte size (proof that Dropbox sync
# finished, same check the i2v proof jobs used) before starting.
#
# RUN: starts a FRESH portable ComfyUI server process for EACH panel
# (loopback only, DEFAULT smart memory + --use-pytorch-cross-attention --
# the proven 14B launch set; the split-attention path OOMs the 14B with a
# single 30.64 GiB allocation, and the 5B recipe's memory flags are not
# used here). Run 1 kept one server for all 18 panels: panels 1-2
# completed, then every later panel died at CLIPTextEncode -- smart
# memory partially unloads the fp8 UMT5 text encoder to fit the 14B
# sampler, and reloading it mid-process fails with "HIP error: invalid
# argument" in the quantized weight move (run-1 server log traceback:
# model_management partially_load -> _quantized_apply). One panel per
# fresh server is exactly the proven i2v proof3 shape. A panel whose
# output mp4 already exists in this folder (from an earlier run) is
# skipped, so the batch resumes where a previous run stopped. For each panel in
# order 01..18 it copies the PNG into ComfyUI/input, submits the official
# Wan 2.2 14B I2V two-stage workflow (fp8 high+low pair, 20 steps split
# 10/10, cfg 3.5, euler/simple, ModelSamplingSD3 shift 5.0, 832x480,
# 49 frames, CreateVideo 16 fps -- the exact graph from i2v proof3, only the
# prompt text, input image name and output prefix change), waits up to
# 40 minutes, then copies the mp4 back here as holdmusic-panel-NN.mp4.
#
# FAILURE ISOLATION: a panel that fails (missing input, submit error,
# timeout, server hiccup) is logged and SKIPPED -- the batch never aborts
# over one panel. Progress is appended line-by-line to
# holdmusic-batch-status.txt in this folder (flushed per line, so the file
# is current even if the PC dies mid-batch). At the end the server is
# stopped, its log is copied here, and Dropbox.exe is started if it is not
# already running so the outputs sync back. No installs, no autostart
# changes, nothing outside D:\videogen and this folder is touched.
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
SERVER_LOG = os.path.join(LOG_DIR, "comfy-server-holdmusic-batch.log")
BASE = "http://127.0.0.1:8188"
HERE = os.path.dirname(os.path.abspath(__file__))
STATUS_FILE = os.path.join(HERE, "holdmusic-batch-status.txt")
INPUT_WAIT_S = 900          # max wait for all panel PNGs to finish syncing
SERVER_WAIT_S = 300         # max wait for ComfyUI to answer after a start
PANEL_TIMEOUT_S = 2400      # 40 min per panel (proof panel took ~16 min)
MIN_MP4_BYTES = 10000
SEED_OVERRIDES = {7: 5555, 8: 1234}  # 07 black at seeds 42+1234; 08 fixed at 1234

# (panel number, input PNG in this folder, exact expected size in bytes,
#  motion prompt written from the storyboard beat)
PANELS = [
    (1, "panel-01.png", 2555101,
     "Slow gentle push-in toward the desk. The three monitors flicker awake one by one, coffee steam curls up through the screen light, the Great Dane asleep across his feet breathes slowly. Warm dawn light, calm cinematic motion."),
    (2, "panel-02.png", 1902452,
     "Almost completely still. Soft morning light in the hallway shifts very slightly, the man stands quietly in the doorway, breathing, headset around his neck. Nobody moves much. Tender, minimal motion."),
    (3, "panel-03.png", 2909704,
     "Nearly still. One Great Dane's ear flicks once; the other sighs and settles deeper into the couch cushions. Gentle breathing, warm lamplight, subtle comic timing, minimal motion."),
    (4, "panel-04.png", 2105283,
     "Slow warm orbit in the kitchen, amber evening light. The woman looks up over her book with a knowing smile; the man gestures gently as he talks, steam rising from his mug. Cozy cinematic motion."),
    (5, "panel-05.png", 1821169,
     "The PC screen light breathes softly; code scrolls slowly on the monitor and the half-built forest on screen sways almost imperceptibly. The dark room stays still around the one glowing window. Quiet late-night motion."),
    (6, "panel-06.png", 2658621,
     "The room gently freezes around the man as he speaks, one hand raised mid-promise; Christmas tree lights twinkle softly while everyone else stays nearly motionless. Warm amber light, a held cinematic moment."),
    (7, "panel-07.png", 2543916,
     "Slow ominous push-in toward a giant glowing teal spreadsheet wall. A huge number 3.1 sits enthroned in a high-backed chair at the center, perfectly still, lit cold blue-green. A tiny man wearing a headset stands far below, looking up. Dark corporate chamber, drifting haze, cinematic."),
    (8, "panel-08.png", 2943163,
     "The giant board of number grids ripples gently like a field when wind crosses it; rows of numbers shimmer. The man studies the board and slowly raises one hand toward the grid. Teal and amber light."),
    (9, "panel-09.png", 2651395,
     "The towering wall of light does not break - a door outlined in warm golden light slowly opens in its center, light spilling out. The small red GPU sits dwarfed at its base. Slow push-in toward the opening door, clean colors."),
    (10, "panel-10.png", 2167058,
     "The black pickup truck towing the white refrigerated trailer rolls steadily down a city street at blue hour, wheels turning, city lights smearing past the trailer's clean white side, the dark restaurant receding behind. Smooth tracking shot."),
    (11, "panel-11.png", 2552844,
     "Dust motes drift slowly in warm window light over Kentucky fields. The woman in the doorway takes one small step into the library; the bookshelves stay still and golden. The camera barely moves. Gentle, reverent motion."),
    (12, "panel-12.png", 2959177,
     "A gentle time-lapse feel: light sweeps across the polished concrete floor and the tiled shower, then the view settles over green acreage toward the deer stand at the tree line. Two Great Danes watch calmly. Golden-hour light."),
    (13, "panel-13.png", 2928196,
     "The envelopes on the desk fold themselves into paper planes and lift away as points of light, joining the rising network of a thousand glowing home machines behind the desk like a sunrise. Warm amber points of light, majestic and slow."),
    (14, "panel-14.png", 1781338,
     "One slow, careful move: the labeled box of notebooks crosses the small gap between the two desks, handed over gently, while the lights on the far desk go down softly, in order. Quiet warm lamplight, reverent minimal motion."),
    (15, "panel-15.png", 2004462,
     "Inside the simple game room on the monitor, the character takes three slow steps across the plain stone floor toward the warm doorway light. The camera holds steady. Modest, real, quietly triumphant motion."),
    (16, "panel-16.png", 3229423,
     "Slow tracking shot along the line of trailers at golden hour as the man walks the line with a clipboard under his arm, calm and unhurried, checking his own rigs. Warm evening light, dust in the air, peaceful forward motion."),
    (17, "panel-17.png", 3234524,
     "Gentle slow push-in on the couch: the man and woman laugh together and settle, the two Great Danes asleep across their laps breathing slowly, rain soft on the window behind them where the truck and trailer wait in the wet light. Warm, joyful, still."),
    (18, "panel-18.png", 2539241,
     "A dark bedroom, almost still. Two Great Danes asleep, breathing slowly; the PC down the hall is dark too. The scene fades to black at the speed of breathing. Everything built is resting."),
]

GRAPH = json.loads('{"1":{"class_type":"CLIPLoader","inputs":{"clip_name":"umt5_xxl_fp8_e4m3fn_scaled.safetensors","device":"default","type":"wan"}},"10":{"class_type":"UNETLoader","inputs":{"unet_name":"wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors","weight_dtype":"default"}},"11":{"class_type":"ModelSamplingSD3","inputs":{"model":["10",0],"shift":5.0}},"12":{"class_type":"KSamplerAdvanced","inputs":{"add_noise":"disable","cfg":3.5,"end_at_step":20,"latent_image":["9",0],"model":["11",0],"negative":["6",1],"noise_seed":0,"positive":["6",0],"return_with_leftover_noise":"disable","sampler_name":"euler","scheduler":"simple","start_at_step":10,"steps":20}},"13":{"class_type":"VAEDecode","inputs":{"samples":["12",0],"vae":["4",0]}},"14":{"class_type":"CreateVideo","inputs":{"fps":16.0,"images":["13",0]}},"15":{"class_type":"SaveVideo","inputs":{"codec":"auto","filename_prefix":"video/i2v14b_proof","format":"auto","video":["14",0]}},"2":{"class_type":"CLIPTextEncode","inputs":{"clip":["1",0],"text":"The black pickup truck towing the white refrigerated trailer drives slowly forward across the parking lot, wheels turning, camera tracking smoothly from the side, warm golden-hour light, gentle realistic motion."}},"3":{"class_type":"CLIPTextEncode","inputs":{"clip":["1",0],"text":"\u8272\u8c03\u8273\u4e3d\uff0c\u8fc7\u66dd\uff0c\u9759\u6001\uff0c\u7ec6\u8282\u6a21\u7cca\u4e0d\u6e05\uff0c\u5b57\u5e55\uff0c\u98ce\u683c\uff0c\u4f5c\u54c1\uff0c\u753b\u4f5c\uff0c\u753b\u9762\uff0c\u9759\u6b62\uff0c\u6574\u4f53\u53d1\u7070\uff0c\u6700\u5dee\u8d28\u91cf\uff0c\u4f4e\u8d28\u91cf\uff0cJPEG\u538b\u7f29\u6b8b\u7559\uff0c\u4e11\u964b\u7684\uff0c\u6b8b\u7f3a\u7684\uff0c\u591a\u4f59\u7684\u624b\u6307\uff0c\u753b\u5f97\u4e0d\u597d\u7684\u624b\u90e8\uff0c\u753b\u5f97\u4e0d\u597d\u7684\u8138\u90e8\uff0c\u7578\u5f62\u7684\uff0c\u6bc1\u5bb9\u7684\uff0c\u5f62\u6001\u7578\u5f62\u7684\u80a2\u4f53\uff0c\u624b\u6307\u878d\u5408\uff0c\u9759\u6b62\u4e0d\u52a8\u7684\u753b\u9762\uff0c\u6742\u4e71\u7684\u80cc\u666f\uff0c\u4e09\u6761\u817f\uff0c\u80cc\u666f\u4eba\u5f88\u591a\uff0c\u5012\u7740\u8d70"}},"4":{"class_type":"VAELoader","inputs":{"vae_name":"wan_2.1_vae.safetensors"}},"5":{"class_type":"LoadImage","inputs":{"image":"panel1.png"}},"6":{"class_type":"WanImageToVideo","inputs":{"batch_size":1,"height":480,"length":49,"negative":["3",0],"positive":["2",0],"start_image":["5",0],"vae":["4",0],"width":832}},"7":{"class_type":"UNETLoader","inputs":{"unet_name":"wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors","weight_dtype":"default"}},"8":{"class_type":"ModelSamplingSD3","inputs":{"model":["7",0],"shift":5.0}},"9":{"class_type":"KSamplerAdvanced","inputs":{"add_noise":"enable","cfg":3.5,"end_at_step":10,"latent_image":["6",2],"model":["8",0],"negative":["6",1],"noise_seed":42,"positive":["6",0],"return_with_leftover_noise":"enable","sampler_name":"euler","scheduler":"simple","start_at_step":0,"steps":20}}}')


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
    """Preflight failure: nothing has run yet, so exit like the proof jobs."""
    log("HOLD MUSIC BATCH FAIL (preflight): %s" % msg)
    stop_server()
    log("=== HOLD MUSIC BATCH DONE (FAILED PREFLIGHT) in %.1f s ===" % (time.time() - START))
    sys.exit(1)


def ensure_dropbox_running():
    """Outputs already sit in a Dropbox folder; make sure Dropbox is awake
    to sync them back. Best-effort only -- never fails the batch."""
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


def run_panel(num, fname, prompt):
    """Animate one panel. Returns (ok, note). Never raises."""
    tag = "panel %02d" % num
    try:
        if not server_alive():
            log("%s: server not answering; attempting one restart" % tag)
            if not start_server():
                return False, "server down and restart failed"
        src_png = os.path.join(HERE, fname)
        input_name = "holdmusic_panel_%02d.png" % num
        dest_png = os.path.join(COMFY, "input", input_name)
        os.makedirs(os.path.dirname(dest_png), exist_ok=True)
        shutil.copyfile(src_png, dest_png)
        if os.path.getsize(dest_png) != os.path.getsize(src_png):
            return False, "input copy size mismatch"
        graph = copy.deepcopy(GRAPH)
        graph["2"]["inputs"]["text"] = prompt
        graph["5"]["inputs"]["image"] = input_name
        graph["15"]["inputs"]["filename_prefix"] = "video/holdmusic_panel_%02d" % num
        if num in SEED_OVERRIDES:
            graph["9"]["inputs"]["noise_seed"] = SEED_OVERRIDES[num]
            log("%s: seed override %d (the seed-42 run produced a black clip)"
                % (tag, SEED_OVERRIDES[num]))
        try:
            resp = http_json(BASE + "/prompt", data={"prompt": graph}, timeout=60)
        except urllib.error.HTTPError as e:
            return False, "prompt rejected HTTP %d: %s" % (e.code, e.read().decode("utf-8", "replace")[-500:])
        prompt_id = resp.get("prompt_id")
        if not prompt_id:
            return False, "no prompt_id in response: %s" % str(resp)[:300]
        if resp.get("node_errors"):
            return False, "node errors: %s" % json.dumps(resp["node_errors"])[:500]
        log("%s: submitted prompt_id %s; generating ..." % (tag, prompt_id))
        p_start = time.time()
        entry = None
        last_note = 0.0
        while time.time() - p_start < PANEL_TIMEOUT_S:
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
            return False, "generation did not finish within %d s" % PANEL_TIMEOUT_S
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
        dest_mp4 = os.path.join(HERE, "holdmusic-panel-%02d.mp4" % num)
        shutil.copyfile(src_mp4, dest_mp4)
        if os.path.getsize(dest_mp4) != size:
            return False, "output copy size mismatch"
        return True, "%.2f MB in %.0f s" % (size / 1e6, time.time() - p_start)
    except Exception as e:
        return False, "unexpected error: %s" % e


# ---------------------------------------------------------------- preflight
try:
    os.remove(STATUS_FILE)
except OSError:
    pass
log("=== HOLD MUSIC FIXUP2: panel 07 retry (seed 5555, new prompt) + panels 13-18 ===")
if not os.path.isfile(EMBED_PY):
    die("embedded python missing: %s" % EMBED_PY)
for model in (r"models\diffusion_models\wan2.2_i2v_high_noise_14B_fp8_scaled.safetensors",
              r"models\diffusion_models\wan2.2_i2v_low_noise_14B_fp8_scaled.safetensors",
              r"models\text_encoders\umt5_xxl_fp8_e4m3fn_scaled.safetensors",
              r"models\vae\wan_2.1_vae.safetensors"):
    if not os.path.isfile(os.path.join(COMFY, model)):
        die("model file missing: %s" % model)

# input staging: wait for every panel PNG to reach its exact expected size
log("staging: waiting up to %d s for all 18 panel PNGs to sync at exact sizes ..." % INPUT_WAIT_S)
deadline = time.time() + INPUT_WAIT_S
ready = {}
while True:
    ready = {}
    for num, fname, size, _prompt in PANELS:
        p = os.path.join(HERE, fname)
        ready[num] = os.path.isfile(p) and os.path.getsize(p) == size
    if all(ready.values()):
        break
    if time.time() > deadline:
        break
    time.sleep(10)
missing = [num for num, ok in ready.items() if not ok]
if missing:
    log("staging: panels NOT at expected size after %d s (will be skipped): %s"
        % (INPUT_WAIT_S, ", ".join("%02d" % n for n in missing)))
else:
    log("staging: all 18 panel PNGs present at exact sizes")

ram = free_ram_gb()
log("gate: free RAM %.1f GB" % ram)
if ram < 8.0:
    die("clean-machine gate: free RAM %.1f GB is under the 8 GB bar" % ram)

# port pre-flight: never talk to an orphaned server from an earlier run
try:
    http_json(BASE + "/system_stats", timeout=5)
    die("port 8188 already answers before we start -- an earlier ComfyUI may still be running; refusing to submit to a server we did not start")
except Exception:
    pass

# ---------------------------------------------------------------- batch run
results = {}
for num, fname, _size, prompt in PANELS:
    if num in missing:
        results[num] = (False, "input PNG missing or wrong size at staging")
        log("panel %02d: SKIP (input missing)" % num)
        continue
    out_mp4 = os.path.join(HERE, "holdmusic-panel-%02d.mp4" % num)
    if os.path.isfile(out_mp4) and os.path.getsize(out_mp4) >= 10240:
        results[num] = (True, "already done in an earlier run (%.2f MB on disk)"
                        % (os.path.getsize(out_mp4) / 1000000.0))
        log("panel %02d: SKIP (output already exists)" % num)
        continue
    log("panel %02d: start (%s)" % (num, fname))
    log("panel %02d: starting fresh server (loopback, DEFAULT smart memory, SDPA attention) ..." % num)
    if not start_server():
        results[num] = (False, "server failed to start")
        log("panel %02d: FAILED (server failed to start; see %s)" % (num, SERVER_LOG))
        stop_server()
        continue
    ok, note = run_panel(num, fname, prompt)
    results[num] = (ok, note)
    log("panel %02d: %s (%s)" % (num, "DONE" if ok else "FAILED", note))
    stop_server()
    time.sleep(5)
try:
    shutil.copyfile(SERVER_LOG, os.path.join(HERE, "holdmusic-batch-server.log"))
    log("server log copied to this folder")
except Exception as e:
    log("could not copy server log: %s" % e)

ensure_dropbox_running()

done = [n for n, (ok, _note) in sorted(results.items()) if ok]
failed = [(n, note) for n, (ok, note) in sorted(results.items()) if not ok]
log("=== HOLD MUSIC BATCH SUMMARY: %d/18 panels animated ===" % len(done))
if done:
    log("done: %s" % ", ".join("%02d" % n for n in done))
for n, note in failed:
    log("not done: %02d (%s)" % (n, note))
log("=== HOLD MUSIC BATCH DONE in %.1f s (%.1f min) ===" % (time.time() - START, (time.time() - START) / 60.0))
