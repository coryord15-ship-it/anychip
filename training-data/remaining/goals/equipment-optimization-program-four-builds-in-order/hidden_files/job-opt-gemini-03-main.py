import subprocess, base64, gzip, hashlib, os, sys, time, json, threading, urllib.request
GEN = "~/pullback-gemini-paste"
BLENDER = "~/blender-4.0.2-linux-x64/blender"
FILES = {
    "build_scene.py": ("TRAINING_PAYLOAD payloads/557e34ac8e62fe75.b64.txt", "1eb5139652bb82f53d9b669555a8fb4f", 37508),
    "render_worker.py": ("TRAINING_PAYLOAD payloads/20838e9c49b48b41.b64.txt", "24f51d4b3ec17a0195acb601c1554593", 2423),
    "run_production.py": ("TRAINING_PAYLOAD payloads/2daeee16bd6206d1.b64.txt", "d0e00e48f01ba1d8edb38038a7be1cbd", 12997)
}

def stream(cmd, cwd, label, timeout=6600):
    """Run cmd, streaming stdout lines live (keeps the stall watchdog fed)."""
    print(f"[{label}] CMD:", " ".join(cmd), flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    def reader():
        for ln in p.stdout:
            lines.append(ln.rstrip())
            print(f"[{label}]", ln.rstrip(), flush=True)
    th = threading.Thread(target=reader, daemon=True); th.start()
    last_hb = 0
    while p.poll() is None:
        if time.time() - t0 > timeout:
            p.kill(); print(f"[{label}] TIMEOUT_KILLED", flush=True); break
        time.sleep(5)
        el = int(time.time() - t0)
        if p.poll() is None and el - last_hb >= 30:
            last_hb = el
            print(f"[{label}] ... {el}s elapsed", flush=True)
    th.join(timeout=10)
    return p.returncode, lines, time.time() - t0

def run(c, t=120):
    try:
        r = subprocess.run(c, shell=True, capture_output=True, text=True, timeout=t)
        return (r.stdout + r.stderr).strip(), r.returncode
    except Exception as e:
        return "ERR " + str(e), -1

# ---------- install Gemini's files, unmodified ----------
os.makedirs(GEN, exist_ok=True)
ok = True
for fn, (b64, md5, size) in FILES.items():
    data = gzip.decompress(base64.b64decode(b64))
    got = hashlib.md5(data).hexdigest()
    open(os.path.join(GEN, fn), "wb").write(data)
    print("INSTALL", fn, len(data), "md5", got, "expect", md5, "MATCH" if got == md5 else "MISMATCH", flush=True)
    ok = ok and (got == md5)
out, rc = run("cd %s && python3 -m py_compile build_scene.py render_worker.py run_production.py && echo COMPILE_OK" % GEN)
print("PY_COMPILE", out, "rc", rc, flush=True)

# ---------- Q-tip probe / flagged unload ----------
qtip_pid, _ = run("pgrep -x llama-server || echo none")
qtip_by_me = False
if qtip_pid != "none":
    print("QTIP_UP pid", qtip_pid, "-- UNLOAD FLAGGED IN THE OPEN in record-pullback-scene.md (Gemini section) before this job was submitted", flush=True)
    print("UNLOAD", run("pkill -TERM -x llama-server; sleep 8; pgrep -x llama-server && (pkill -KILL -x llama-server; sleep 4) || true; pgrep -x llama-server || echo qtip-down-confirmed")[0], flush=True)
    qtip_by_me = True
else:
    print("QTIP_ALREADY_DOWN (another crew's flagged block) -- leaving the process exactly as found", flush=True)
print("VRAM_GPU0", run("rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 'GPU\\[0\\]'")[0], flush=True)

build_s = render_s = assemble_s = None
frame_times = []
try:
    # ---------- stage 1: build (their build_scene.py, tarball Blender) ----------
    job_t0 = time.time()
    rc, lines, build_s = stream([BLENDER, "-b", "--python", GEN + "/build_scene.py"], GEN, "BUILD")
    blend = "~/pullback_master.blend"  # their relative save resolves to Blender's file-layer base on this box
    built = any("BUILD_COMPLETE" in ln for ln in lines) and os.path.isfile(blend) and os.path.getmtime(blend) >= job_t0 - 5
    print("BUILD_RC", rc, "BUILD_SECONDS", round(build_s, 2), "BLEND_EXISTS", os.path.isfile(blend),
          "BLEND_SIZE", os.path.getsize(blend) if os.path.isfile(blend) else 0, "BUILD_OK", built, flush=True)
    if not built:
        print("PILOT_ABORTED_AT_BUILD", flush=True)
    else:
        # ---------- stage 2: pilot render (their render_worker.py, frames 121-216) ----------
        rc, lines, render_s = stream([BLENDER, "-b", "~/pullback_master.blend", "--python", GEN + "/render_worker.py",
                                      "--", "--mode", "pilot", "--outdir", GEN + "/frames_pilot"], GEN, "RENDER")
        for ln in lines:
            if ln.startswith("FRAME_DONE|"):
                parts = ln.split("|")
                try: frame_times.append(float(parts[4]))
                except Exception: pass
        nframes, _ = run("ls %s/frames_pilot/*.png 2>/dev/null | wc -l" % GEN)
        print("RENDER_RC", rc, "RENDER_SECONDS", round(render_s, 2), "FRAMES_DONE_LINES", len(frame_times),
              "FRAME_FILES", nframes, flush=True)
        if frame_times:
            print("FRAME_TIME_SUM", round(sum(frame_times), 2), "AVG", round(sum(frame_times)/len(frame_times), 3),
                  "MIN", min(frame_times), "MAX", max(frame_times), flush=True)
        # ---------- stage 3: assemble (their exact ffmpeg recipe) ----------
        t0 = time.time()
        acmd = ("ffmpeg -y -framerate 24 -start_number 121 -i frames_pilot/frame_%04d.png "
                "-f lavfi -i anullsrc=channel_layout=stereo:sample_rate=48000 "
                "-c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -c:a aac -b:a 192k -shortest pullback-pilot.mp4")
        out, arc = run("cd %s && %s" % (GEN, acmd), t=600)
        assemble_s = time.time() - t0
        mp4 = os.path.join(GEN, "pullback-pilot.mp4")
        print("ASSEMBLE_RC", arc, "ASSEMBLE_SECONDS", round(assemble_s, 2), "MP4_EXISTS", os.path.isfile(mp4), flush=True)
        if os.path.isfile(mp4):
            print("MP4_MD5", hashlib.md5(open(mp4, "rb").read()).hexdigest(), "MP4_SIZE", os.path.getsize(mp4), flush=True)
            print("FFPROBE", run("ffprobe -v error -show_entries format=duration,size -show_entries stream=codec_name,width,height,r_frame_rate -of default=noprint_wrappers=1 %s" % mp4)[0], flush=True)
        for f in ("frame_0121.png", "frame_0168.png", "frame_0216.png"):
            fp = os.path.join(GEN, "frames_pilot", f)
            print("STILL", f, os.path.getsize(fp) if os.path.isfile(fp) else "MISSING", flush=True)
finally:
    # ---------- Q-tip reload (only if THIS job unloaded it) ----------
    if qtip_by_me:
        print("QTIP_RELOAD starting (champion config)", flush=True)
        env = dict(os.environ)
        env["HIP_VISIBLE_DEVICES"] = "0"; env["TENSILE_AUTO_GSU_ALGO"] = "1"
        env["HIPBLASLT_TENSILE_LIBPATH"] = "~/hipblaslt-override/library"; env["HF_HUB_OFFLINE"] = "1"
        cmd = ["~/src/llama.cpp/build-hip-mgr/bin/llama-server",
               "-m", "~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
               "-ngl", "99", "--n-cpu-moe", "20", "-c", "131072", "-ctk", "q8_0", "-ctv", "q8_0",
               "--host", "127.0.0.1", "--port", "8080"]
        OUT = "~/qtip-2026"
        logf = open(OUT + "/server-gemini-reload.log", "wb")
        p = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=OUT)
        open(OUT + "/server.pid", "w").write(str(p.pid))
        print("QTIP_NEW_PID", p.pid, flush=True)
        healthy = False
        for i in range(70):
            time.sleep(10)
            try:
                with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
                    if r.status == 200: healthy = True; print("QTIP_HEALTH_OK at", (i+1)*10, "s", flush=True); break
            except Exception as e:
                if i % 6 == 0: print("QTIP_HEALTH_WAIT", (i+1)*10, "s", str(e)[:60], flush=True)
        print("QTIP_HEALTH", healthy, flush=True)
        if healthy:
            payload = {"model": "qtip", "messages": [{"role": "user", "content": "Reply with exactly one line: the capital of Japan and nothing else."}], "temperature": 0.0, "max_tokens": 64}
            req = urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=900) as r: d = json.loads(r.read().decode())
                print("QTIP_SMOKE", json.dumps(d["choices"][0]["message"].get("content")), flush=True)
            except Exception as e:
                print("QTIP_SMOKE_ERR", str(e)[:120], flush=True)
        else:
            print("QTIP_RELOAD_FAILED -- flag for the parent agent", flush=True)
    else:
        print("QTIP_LEFT_AS_FOUND (was down under another crew's flag; their closing reload owns it)", flush=True)
print("TIMING_SUMMARY build_s=%s render_s=%s assemble_s=%s frames=%d" % (
    None if build_s is None else round(build_s, 2), None if render_s is None else round(render_s, 2),
    None if assemble_s is None else round(assemble_s, 2), len(frame_times)), flush=True)
print("[done] gemini-pilot-main")
