import subprocess, os, json, time, datetime, base64, gzip, hashlib
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
GEN="~/pullback-generator"
JL="~/joe-link"
now=datetime.datetime.now().strftime("%Y-%m-%d %I:%M %p")
# ---------- plant the Q-tip unload flag IN THE OPEN ----------
ph=json.load(open(JL+"/opt-pullback-phases.json"))
ph["items"][4]["state"]="running"
ph["items"][4]["note"]=("Q-TIP UNLOAD FLAGGED IN THE OPEN at "+now+" (box time): Q-tip holds 16.63 of 17.10 GB on the RX 9070 XT (probe pullback-08), so Eevee cannot render beside it. Q-tip is unloaded for the visual-fix render block (frame-48 still iterations + the 96-frame pilot re-run). Reload + verify is the closing job of this run, immediately after the pilot. Standing rule followed: flag first, reload right after.")
ph["updated"]=datetime.datetime.now().strftime("%Y-%m-%dT%H:%M:%S")
open(JL+"/opt-pullback-phases.json","w").write(json.dumps(ph)+"\n")
print("UNLOAD_FLAGGED", now, flush=True)
# ---------- unload Q-tip ----------
print("QTIP_HEALTH_PRE", run("curl -s -m 8 http://127.0.0.1:8080/health || echo no-answer")[0], flush=True)
print("UNLOAD", run("pkill -TERM -x llama-server; sleep 8; pgrep -x llama-server && (pkill -KILL -x llama-server; sleep 4) || true; pgrep -x llama-server || echo qtip-down-confirmed")[0], flush=True)
print("VRAM_AFTER_UNLOAD", run("rocm-smi --showmeminfo vram 2>/dev/null | grep -A1 'GPU\\[0\\]'")[0], flush=True)
# ---------- install the fixed pb_build.py ----------
data=gzip.decompress(base64.b64decode("TRAINING_PAYLOAD payloads/b5a380656e6c22ee.b64.txt"))
open(GEN+"/pb_build.py.bak-visualfix","wb").write(open(GEN+"/pb_build.py","rb").read())
open(GEN+"/pb_build.py","wb").write(data)
print("PB_MD5", hashlib.md5(data).hexdigest(), "expect", "574e26e8a79b60b6fddfc6c671736ea6", flush=True)
out,rc=run("python3 -m py_compile "+GEN+"/pb_build.py && echo COMPILE_OK")
print("COMPILE", out, "rc", rc, flush=True)
print("[done] pullback-unload-transfer")
