import json, urllib.request, os, sys
proxy = os.environ["HTTPS_PROXY"].rsplit(":", 1)[0] + ":3130"
os.environ["http_proxy"] = proxy; os.environ["https_proxy"] = proxy
path = sys.argv[1] if len(sys.argv) > 1 else "/status"
req = urllib.request.Request("http://<tailscale-ip>:8799" + path)
print(urllib.request.urlopen(req, timeout=30).read().decode()[:4000])
