import subprocess, base64, gzip, hashlib, os, sys, time, json, threading, urllib.request
GEN = "~/pullback-gemini-paste"
BLENDER = "~/blender-4.0.2-linux-x64/blender"
FILES = {
    "build_scene.py": ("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", "1eb5139652bb82f53d9b669555a8fb4f", 37508),
    "render_worker.py": ("H4sIAAAAAAAC/9VW32/bNhB+919x0IBFRmxFVtUs9eYBGZr2aS3QpHsZBoK2TjYXShRIyj+W5n/fkZQtO8nWYm/zC5W7j3f3fTweI6pGaQvzZjcQ4dPszP5THb6sqHAwKLCEJVrG9TIuJV+OgCy8lXb2QdU4nA6AfqIE5wNRu1AJYdfB4Z3FFmYHeyLqArc+1LCHlB51DhP4CSTW8R497MO4n0bb6j7H792mPwZHzq68UDlvGrljqiEu4i8smEFrRb00sVngofooivx62yAW4wMYGm5MQEwSuLu+hk9ItWu45VUj0UzhMofxz5DlEGfJ5RZK3JDXBO+Pfsc5mIZbwSUYy+dCCruDlSjQQK2EQSdYpaxQddAiS+CtMHwuEd7fXX+E7+FWlRZuV7xQGwNxJWpRUbC1MC0tdFB8YYHTqem5sFxemA3XFZgFpwpGIEkkBEO7fV1rxzwkepV0QaHiDRiiS3QmaZZfZGl+5Vi9nmQXzuDheQKfqVpDCaUoBWmzUVoWMOeL+6VWbV0ArrlsuaNCVRcdicAN5rLVoNaoV8iLE8kR14iuO9xxJP6v3p5Yzpn2mrNOVYJ2JQVEa5AtLVdkf8elwScuQ+ox06n3HBI8bNHOCUoaEOSMeJ+9AOGkadGjnDJnT5LNpVIVOe90e5zEm5ldaTQrRZrNqJuyZ35RW6yNa48ZpEl65QFBlaBA4BMOYHec5QS0BzDTzgtBbeLkp4jhNlRc1HHX9JUqHJP91Y7GY2eJRhAZqxb3UegT1VpWCH0KJCPZHDS5KDWv0LCTPSap+D0SxMTd/hHgVhjL1P3M1T0c9JVTaBpEyUKRAFubeNtgP1RCkTOIGiGVjfph8B38gtT2Gaha7qbw5hJCIRDnxt2HLC8bMxyRI92+ztPDPrqF2rLSHUI2OVhJO2/LJpc98lhWOjslW9fLzM0yivpVnDujk8z/gGtQk8fypVNikj7d8C8X4VXXRfJYqHAQ05cIP6P7Q5Z+E93Jm+zb+E7Sq/9I+JTEYQT//4i431cenY6wwZ6c5u4x+I0mKN5orXRcRp/r+1ptai/KFB7c8hh1F8cqmvWUNPAfH7Q577QplXbv6ShcCvfIYN1WqLnFWPN6iXG3Y9SFoI10WbxxNjl6c21KWdz/AQmRLdmCJr1FHQ+faOPTOJqx/xq+LF0pJNJjuKKQNCLcV/KnooF0mBFlFAI9+GWa5sVj0tTLqI/nJoVqTH8Ybok3WlhKb4WU3XjZ4wv7cv2kme3Pq9E0fUnyd5+uf71hbz9+uPnyQPI9fnnwQtPqC6K1sNMkLx9p9JWyNav9MKPeZax2pTPfv4y5SctY175h7A7+BtoI3qB3CQAA", "24f51d4b3ec17a0195acb601c1554593", 2423),
    "run_production.py": ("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", "d0e00e48f01ba1d8edb38038a7be1cbd", 12997)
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
