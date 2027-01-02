import json, sys, urllib.request, os
proxy = os.environ["HTTPS_PROXY"].rsplit(":", 1)[0] + ":3130"
os.environ["http_proxy"] = proxy
os.environ["https_proxy"] = proxy
jid = sys.argv[1]
r = urllib.request.urlopen(f"http://<tailscale-ip>:8799/status?id={jid}", timeout=30)
d = json.loads(r.read().decode())
print("KEYS:", list(d.keys()))
for k, v in d.items():
    s = v if isinstance(v, str) else json.dumps(v)
    print(f"--- {k} ({len(s)} chars) ---")
    print(s[-4000:])
