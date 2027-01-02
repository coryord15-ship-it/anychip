import os,urllib.request,json
proxy=os.environ["HTTPS_PROXY"].rsplit(":",1)[0]+":3130";os.environ["http_proxy"]=proxy;os.environ["https_proxy"]=proxy
d=json.loads(urllib.request.urlopen("http://<tailscale-ip>:8799/watch-data",timeout=12).read())
print(list(d)); print("QUEUE",json.dumps(d.get("queue"),indent=1)[:4000]); print("HIST",[(h.get('id'),h.get('state')) for h in d.get('history',[])][:10])
