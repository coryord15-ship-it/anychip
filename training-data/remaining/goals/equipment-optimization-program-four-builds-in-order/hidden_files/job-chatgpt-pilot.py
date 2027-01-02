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
data=gzip.decompress(base64.b64decode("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"))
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
