import os, json, base64

PATH = r"~\joe-link-output\qtip-grading\task1-answer3.txt"
try:
    with open(PATH, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()
    b = base64.b64encode(text.encode("utf-8")).decode("ascii")
    print(json.dumps({"ok": True, "chars": len(text), "b64_len": len(b)}))
    for i in range(0, len(b), 3000):
        print(b[i:i + 3000])
except Exception as e:
    print(json.dumps({"ok": False, "error": str(e)[:200]}))
