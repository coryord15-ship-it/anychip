import json, os
JOB_DIR = r"D:\Dropbox\Dropbox\joe-link\jobs\20261226-122055-anychip-pstate-hold"
log = None
for name in os.listdir(JOB_DIR):
    if name.endswith((".log", ".txt", ".out")):
        p = os.path.join(JOB_DIR, name)
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        if "RESULT" in text:
            log = text
for line in log.splitlines():
    if not line.startswith("RESULT {"):
        continue
    d = json.loads(line[7:])
    if d.get("kind") == "summary":
        for dev in d["devices"]:
            dev.pop("samples", None)
        print("SUMMARY " + json.dumps(d), flush=True)
    else:
        print(line, flush=True)
print("=== FETCH-PSTATE-DIGEST DONE (status=done) ===", flush=True)
