import json, urllib.request
payload={"model":"qtip","messages":[{"role":"user","content":"Reply with exactly one line: 2+2 equals what?"}],"temperature":0.0,"max_tokens":256}
req=urllib.request.Request("http://127.0.0.1:8080/v1/chat/completions", data=json.dumps(payload).encode(), headers={"Content-Type":"application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=600) as r: d=json.loads(r.read().decode())
m=d["choices"][0]["message"]
print("SMOKE_CONTENT", json.dumps(m.get("content")), "finish", d["choices"][0].get("finish_reason"), "usage", d.get("usage"))
print("[done] qtip-smoke2")
