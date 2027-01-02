
import glob, json, os
hits = []
for root in [os.getcwd(), r"D:\Dropbox\Dropbox\joe-link"]:
    hits += glob.glob(os.path.join(root, "**", "resident-*-server.log"), recursive=True)
print("CWD", os.getcwd())
print("RESULT " + json.dumps({"kind": "logs", "hits": hits}))
for h in hits[:1]:
    print("FILE", h)
    with open(h, "rb") as fh:
        data = fh.read().decode("utf-8", "replace")
    print("LOG_BEGIN")
    print(data[:4000])
    print("LOG_END")
print("=== LOGFIND DONE (status=done) ===")
