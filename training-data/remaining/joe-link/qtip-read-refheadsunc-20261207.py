import json, base64, gzip

PATH = r"~\joe-link-output\qtip-grading\refusal-uncensored-heads.json"
try:
    with open(PATH, "rb") as f:
        raw = f.read()
    blob = base64.b64encode(gzip.compress(raw, 9)).decode("ascii")
    print(json.dumps({"ok": True, "raw_bytes": len(raw),
                      "gz_b64_len": len(blob)}))
    for i in range(0, len(blob), 3000):
        print(blob[i:i + 3000])
except Exception as e:
    print(json.dumps({"ok": False, "error": str(e)[:200]}))
