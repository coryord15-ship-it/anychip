import os, json, urllib.request, sys, time
proxy=os.environ["HTTPS_PROXY"].rsplit(":",1)[0]+":3130"
os.environ["http_proxy"]=proxy; os.environ["https_proxy"]=proxy
K=os.environ["UNSLOTH_KEY"]; B="http://<tailscale-ip>:1615"
def call(m,p,data=None,t=30):
    r=urllib.request.Request(B+p,method=m,data=json.dumps(data).encode() if data is not None else None,
        headers={"Authorization":"Bearer "+K,"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(r,timeout=t) as x: return x.status, x.read().decode()
    except urllib.error.HTTPError as e: return e.code, e.read().decode()
    except Exception as e: return 0,str(e)
if __name__=="__main__":
    for p in sys.argv[1:]:
        s,b=call("GET",p); print("==",p,s); print(b[:3000])
