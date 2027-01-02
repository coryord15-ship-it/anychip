import base64, hashlib, os
FILES = [('D:\\tools\\fix193658\\test_coordinate_descent_tuner.py', 'TRAINING_PAYLOAD payloads/ee49b400c49b2915.b64.txt', 'c7286df63bcfabd2b0a41b6707fcf55b7a2f0dc8fa41ed44056590af1d5be37c', 46670), ('D:\\tools\\fix193658\\test_benchmarking.py', 'TRAINING_PAYLOAD payloads/d163f16032abb0d5.b64.txt', 'd61c84d5d11dbc7b387416cb9771dd6a73da22f01ad0b6d43525504df55de5ff', 65355)]
for dest, b64, want_sha, want_size in FILES:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    data = base64.b64decode(b64)
    with open(dest, "wb") as f:
        f.write(data)
    got_sha = hashlib.sha256(data).hexdigest()
    ok = (got_sha == want_sha) and (len(data) == want_size)
    print("RESULT", dest, len(data), got_sha[:16], "OK" if ok else "MISMATCH", flush=True)
print("=== FIX193658 DEPLOY2 DONE (status=done) ===", flush=True)
