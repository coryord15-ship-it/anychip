import base64, hashlib, os, time
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
data = base64.b64decode("TRAINING_PAYLOAD payloads/df72b5ce3dbd7950.b64.txt")
path = r"D:\our-exl3\doors\doors_lib.py"
with open(path, "wb") as f:
    f.write(data)
back = open(path, "rb").read()
log(f"wrote doors_lib.py {len(data)} bytes sha256={hashlib.sha256(back).hexdigest()}")
assert hashlib.sha256(back).hexdigest() == "798b8c41341a36f35eddacd0e94dd4b3ffca74d21e49fae6ae725d9c1c43fb62"
assert b"_nearest_candidates" in back
print("PROGRESS label=doors-deploy2 done=1 total=1 value=done", flush=True)
log("=== DOORS DEPLOY2 DONE (status=done) ===")
