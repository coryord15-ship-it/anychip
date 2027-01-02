import base64, hashlib, json
FILES = {
 "~/joe-link/opt-grab-phases.json": "TRAINING_PAYLOAD payloads/f1ceccb7ecc10562.b64.txt",
 "~/joe-link/opt-hiptensor-phases.json": "TRAINING_PAYLOAD payloads/f3a7d6140224816e.b64.txt",
}
for path, b64 in FILES.items():
    data = base64.b64decode(b64)
    with open(path, "wb") as f:
        f.write(data)
    back = open(path, "rb").read()
    d = json.loads(back.decode("utf-8"))
    states = [(i.get("name","")[:60], i.get("state")) for i in d.get("items",[])]
    print("WROTE", path, "bytes", len(back), "sha256", hashlib.sha256(back).hexdigest(), "updated", d.get("updated"))
    for n, s in states:
        print("  ", s, "|", n)
print("[hb] sync done")
