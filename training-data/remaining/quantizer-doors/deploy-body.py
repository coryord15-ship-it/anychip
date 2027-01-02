import base64, os, time
def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)
os.makedirs(r"D:\our-exl3\doors", exist_ok=True)
data = base64.b64decode("TRAINING_PAYLOAD payloads/dd893409d248f6ee.b64.txt")
with open(r"D:\our-exl3\doors\doors_lib.py", "wb") as f:
    f.write(data)
log(f"wrote doors_lib.py {len(data)} bytes")
print("PROGRESS label=doors-deploy done=1 total=1 value=done", flush=True)
log("=== DOORS DEPLOY DONE (status=done) ===")
