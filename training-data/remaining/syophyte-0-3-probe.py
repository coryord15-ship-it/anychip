import os, urllib.request, urllib.error
proxy = os.environ["HTTPS_PROXY"].rsplit(":",1)[0]+":3130"
os.environ["http_proxy"]=proxy; os.environ["https_proxy"]=proxy
B="http://<tailscale-ip>:8799"
for p in ["/watch-data"]:
    try:
        r=urllib.request.urlopen(B+p,timeout=12); d=r.read().decode(errors='replace')
        print(p, r.status, len(d)); print(d[:2500]); print("----")
        if p=="/watch": open("~/workspace/syophyte-0-3-watch-now.html","w").write(d)
    except Exception as e: print(p,"ERR",e)
