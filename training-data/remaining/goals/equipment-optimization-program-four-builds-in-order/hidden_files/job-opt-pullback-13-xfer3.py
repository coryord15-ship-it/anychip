import subprocess, base64, gzip, hashlib
def run(c,t=120):
    try:
        r=subprocess.run(c,shell=True,capture_output=True,text=True,timeout=t); return (r.stdout+r.stderr).strip(), r.returncode
    except Exception as e: return "ERR "+str(e), -1
GEN="~/pullback-generator"
data=gzip.decompress(base64.b64decode("TRAINING_PAYLOAD payloads/4ddd324f6017f7a5.b64.txt"))
open(GEN+"/pb_build.py","wb").write(data)
print("PB_MD5", hashlib.md5(data).hexdigest(), "expect", "80354485dcdbfdb9f04675e82cf54aaa", flush=True)
out,rc=run("python3 -m py_compile "+GEN+"/pb_build.py && echo COMPILE_OK")
print("COMPILE", out, "rc", rc, flush=True)
print("QTIP_STILL_DOWN", run("pgrep -x llama-server || echo qtip-down-confirmed")[0], flush=True)
print("[done] pullback-xfer")
