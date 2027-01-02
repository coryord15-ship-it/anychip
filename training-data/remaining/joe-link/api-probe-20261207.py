import urllib.request, urllib.error, json

out = {}

URLS = [
    ("llama_server_root",   "http://127.0.0.1:38968/"),
    ("llama_server_health", "http://127.0.0.1:38968/health"),
    ("llama_server_models", "http://127.0.0.1:38968/v1/models"),
    ("llama_server_props",  "http://127.0.0.1:38968/props"),
    ("port8888_root",       "http://127.0.0.1:8888/"),
    ("port8888_models",     "http://127.0.0.1:8888/v1/models"),
    ("crm_51737_root",      "http://127.0.0.1:51737/"),
    ("lmstudio_1298_models", "http://127.0.0.1:1298/v1/models"),
]

def fetch(url, timeout=6):
    req = urllib.request.Request(url, method="GET",
                                 headers={"User-Agent": "joe-link-api-probe"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = r.read(1500)
            return {"status": r.status,
                    "server": r.headers.get("Server"),
                    "content_type": r.headers.get("Content-Type"),
                    "body": body.decode("utf-8", errors="replace")[:1200]}
    except urllib.error.HTTPError as e:
        try:
            body = e.read(1500).decode("utf-8", errors="replace")[:1200]
        except Exception:
            body = ""
        return {"status": e.code, "server": e.headers.get("Server") if e.headers else None,
                "body": body}
    except Exception as ex:
        return {"error": type(ex).__name__ + ": " + str(ex)[:200]}

for name, url in URLS:
    out[name] = fetch(url)

print(json.dumps(out, indent=1))
