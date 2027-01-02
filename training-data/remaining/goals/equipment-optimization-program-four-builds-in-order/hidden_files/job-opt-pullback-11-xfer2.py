import subprocess, base64, gzip, hashlib
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
GEN="~/pullback-generator"
data=gzip.decompress(base64.b64decode("TRAINING_PAYLOAD payloads/ba6cba462ebdbaa4.b64.txt"))
open(GEN+"/pb_build.py","wb").write(data)
print("PB_MD5", hashlib.md5(data).hexdigest(), "expect", "199562102c57c84c668d5402724839ad", flush=True)
out,rc=run("python3 -m py_compile "+GEN+"/pb_build.py && echo COMPILE_OK")
print("COMPILE", out, "rc", rc, flush=True)
print("QTIP_STILL_DOWN", run("pgrep -x llama-server || echo qtip-down-confirmed")[0], flush=True)
print("[done] pullback-xfer")
