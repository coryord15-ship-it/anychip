import base64, hashlib, os
FILES = [('D:\\tools\\fix193658\\patched\\coordinate_descent_tuner.py', 'TRAINING_PAYLOAD payloads/90d64c38f93c7c82.b64.txt', '93faa0c794fc7c7718764d4204d366c88f9546f0127eaf8312259683a8782c67', 27275), ('D:\\tools\\fix193658\\patched\\benchmarking.py', 'TRAINING_PAYLOAD payloads/88079f8e0dea2b33.b64.txt', 'efb3e3594ef93e98700935ba21a2450e6c37ce73638d4921feedf79e6a65ebe9', 54200)]
for dest, b64, want_sha, want_size in FILES:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    data = base64.b64decode(b64)
    with open(dest, "wb") as f:
        f.write(data)
    got_sha = hashlib.sha256(data).hexdigest()
    ok = (got_sha == want_sha) and (len(data) == want_size)
    print("RESULT", dest, len(data), got_sha[:16], "OK" if ok else "MISMATCH", flush=True)
print("=== FIX193658 DEPLOY1 DONE (status=done) ===", flush=True)
