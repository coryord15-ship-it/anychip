import subprocess, os, time, json, urllib.request, datetime, base64, gzip, hashlib
def run(c,t=120,env=None):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t,env=env); return (r.stdout+r.stderr).strip(), r.returncode
    except subprocess.TimeoutExpired: return "TIMEOUT after %ss"%t, -9
    except Exception as e: return "ERR "+str(e), -1
TEST="~/chatgpt-pullback-test"
OUT=TEST+"/renders/pilot"
BLENDER="~/blender-4.0.2-linux-x64/blender"
os.makedirs(OUT, exist_ok=True)
now=datetime.datetime.now().strftime("%Y-%m-%d %I:%M %p")
print("=== CHATGPT PACKAGE PILOT (Phase 2) — Cory approved in plain words Dec 14 11:52 PM; pilot only; stages driven manually; their runner NOT used; their code UNMODIFIED ===", flush=True)
print("JOB_START", now, flush=True)
# ---------- Q-tip state at start ----------
pre,prc=run("pgrep -x llama-server || echo none")
health=run("curl -s -m 6 http://127.0.0.1:8080/health || echo no-answer")[0]
print("QTIP_PRE pgrep:", pre, "| health:", health[:120], flush=True)
print("VRAM_PRE", run("rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 'GPU\[0\]' | head -4")[0], flush=True)
i_unloaded=False
if prc==0 and pre and pre!="none":
    print("QTIP_UNLOAD_FLAGGED_IN_OPEN: Q-tip is UP and holds the 9070 XT VRAM; Eevee cannot render beside it. Unloading Q-tip for this ChatGPT-package pilot render ONLY. Reload + verify follows immediately after the render block, inside this same job. (Flag also written in the VM-side record before submission.)", flush=True)
    print("UNLOAD", run("pkill -TERM -x llama-server; sleep 8; pgrep -x llama-server && (pkill -KILL -x llama-server; sleep 4) || true; pgrep -x llama-server || echo qtip-down-confirmed")[0], flush=True)
    print("VRAM_AFTER_UNLOAD", run("rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 'GPU\[0\]' | head -4")[0], flush=True)
    i_unloaded=True
else:
    print("QTIP_ALREADY_DOWN at job start (state as found — the Pullback fix-run block unloaded it under its own flag). Not touching the process; state left exactly as found.", flush=True)
# ---------- install their scene script, unmodified ----------
data=gzip.decompress(base64.b64decode("TRAINING_PAYLOAD payloads/497c8e9e9bececd5.b64.txt"))
open(TEST+"/pullback_scene.py","wb").write(data)
print("SCENE_MD5", hashlib.md5(data).hexdigest(), "expect", "34385fc4751d7f3291c00ff87f3180d0", "bytes", len(data), flush=True)
print("PY_COMPILE", run("python3 -m py_compile "+TEST+"/pullback_scene.py && echo COMPILE_OK")[0], flush=True)
# ---------- stage 1+2: build + pilot render (their script does both, background mode, exactly as their runner calls it) ----------
t0=time.time()
bout,brc=run(f"cd {TEST} && {BLENDER} -b --python {TEST}/pullback_scene.py -- --mode pilot --quality stock --out {OUT} > {TEST}/blender-pilot.log 2>&1", t=3300)
render_wall=time.time()-t0
print("BLENDER_EXIT", brc, "wall_s", round(render_wall,1), flush=True)
print("BLENDER_LOG_TAIL", run(f"tail -25 {TEST}/blender-pilot.log")[0], flush=True)
# ---------- inventory ----------
print("OUT_LS", run(f"ls -la {OUT} | head -30")[0], flush=True)
print("FRAME_COUNT_PNG", run(f"ls {OUT}/frame_*.png 2>/dev/null | wc -l")[0], flush=True)
print("FRAME_COUNT_PNGPNG", run(f"ls {OUT}/frame_*.png.png 2>/dev/null | wc -l")[0], flush=True)
print("FIRST_FRAMES", run(f"ls {OUT}/frame_* 2>/dev/null | head -5")[0], flush=True)
print("TIMING_JSON", run(f"cat {OUT}/pilot_stock_timing.json 2>/dev/null || echo no-timing-json")[0], flush=True)
print("RENDER_LOG_TAIL", run(f"tail -3 {OUT}/pilot_stock_render.log 2>/dev/null || echo no-render-log")[0], flush=True)
# ---------- stage 3: assemble (their runner's ffmpeg settings, inputs-first ordering) ----------
pat=None
chk,_=run(f"test -f {OUT}/frame_0120.png && echo yes || echo no")
if chk.strip()=="yes": pat=OUT+"/frame_%04d.png"
else:
    chk2,_=run(f"test -f {OUT}/frame_0120.png.png && echo yes || echo no")
    if chk2.strip()=="yes": pat=OUT+"/frame_%04d.png.png"
print("FRAME_PATTERN", pat, flush=True)
mp4=TEST+"/chatgpt-pullback-pilot.mp4"
if pat:
    t1=time.time()
    aout,arc=run(f"ffmpeg -y -framerate 24 -start_number 120 -i {pat} -f lavfi -i anullsrc=channel_layout=stereo:sample_rate=48000 -frames:v 96 -vf scale=960:540:flags=lanczos -c:v libx264 -preset slow -crf 18 -pix_fmt yuv420p -shortest -c:a aac -b:a 192k {mp4}", t=900)
    print("ASSEMBLE_EXIT", arc, "wall_s", round(time.time()-t1,1), flush=True)
    print("ASSEMBLE_TAIL", aout[-600:], flush=True)
    print("MP4_PROBE", run(f"ffprobe -v error -show_entries format=duration,size -show_entries stream=codec_name,width,height {mp4} 2>&1 | head -20")[0], flush=True)
    for nm,ss in [("start","0.0"),("mid","1.96"),("end","3.92")]:
        print("STILL_"+nm.upper(), run(f"ffmpeg -y -v error -ss {ss} -i {mp4} -frames:v 1 {TEST}/chatgpt-still-{nm}.png && ls -la {TEST}/chatgpt-still-{nm}.png")[0], flush=True)
else:
    print("ASSEMBLE_SKIPPED — no frame files matched either pattern", flush=True)
# ---------- fetch server on its OWN port (8901; the fix-run's 8899 left untouched) ----------
run("pkill -f 'http.server 8901'; sleep 1")
subprocess.Popen(["python3","-m","http.server","8901","--bind","<tailscale-ip>","--directory",TEST],
                 stdout=open("/tmp/cgpt-http.log","ab"), stderr=subprocess.STDOUT, start_new_session=True)
time.sleep(2)
print("FETCH_SERVER", run("curl -s -m 5 -o /dev/null -w '%{http_code}' http://<tailscale-ip>:8901/chatgpt-pullback-pilot.mp4")[0], flush=True)
# ---------- Q-tip restore (only if THIS job unloaded it) ----------
if i_unloaded:
    OUTQ="~/qtip-2026"
    env=dict(os.environ)
    env["HIP_VISIBLE_DEVICES"]="0"; env["TENSILE_AUTO_GSU_ALGO"]="1"
    env["HIPBLASLT_TENSILE_LIBPATH"]="~/hipblaslt-override/library"; env["HF_HUB_OFFLINE"]="1"
    cmd=["~/src/llama.cpp/build-hip-mgr/bin/llama-server",
     "-m","~/q1/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
     "-ngl","99","--n-cpu-moe","20","-c","131072","-ctk","q8_0","-ctv","q8_0",
     "--host","127.0.0.1","--port","8080"]
    logf=open(OUTQ+"/server-chatgpt-pilot-reload.log","wb")
    p=subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env, start_new_session=True, cwd=OUTQ)
    open(OUTQ+"/server.pid","w").write(str(p.pid)); print("QTIP_RELOAD_PID", p.pid, flush=True)
    ok=False
    for i in range(70):
        time.sleep(10)
        try:
            with urllib.request.urlopen("http://127.0.0.1:8080/health", timeout=5) as r:
                if r.status==200: print(f"[hb] health ok at {(i+1)*10}s", flush=True); ok=True; break
        except Exception as e: print(f"[hb] t={(i+1)*10}s {str(e)[:50]}", flush=True)
    print("QTIP_HEALTH_OK", ok, flush=True)
    if ok:
        payload={"model":"qtip","messages":[{"role":"user","content":"Reply with exactly one line: the capital of Japan and nothing else."}],"temperature":0.0,"max_tokens":64}
        req=urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=900) as r: d=json.loads(r.read().decode())
            print("QTIP_SMOKE", json.dumps(d["choices"][0]["message"].get("content")), "finish", d["choices"][0].get("finish_reason"), flush=True)
        except Exception as e: print("QTIP_SMOKE_ERR", str(e)[:200], flush=True)
    print("QTIP_NET", run("ss -tpn 2>/dev/null | grep llama-server || echo no-established-server-connections")[0], flush=True)
else:
    print("QTIP_RESTORE_SKIPPED — this job did not unload Q-tip (it was already down); state left as found.", flush=True)
print("[done] chatgpt-pilot")
