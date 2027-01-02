import os, re, json, time, urllib.request, urllib.error

BASE = "http://127.0.0.1:8888"
MODEL_ID = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
STUDIO = r"~\.unsloth\studio"
out = {"steps": []}

def http(method, path, body=None, timeout=15):
    data = None
    headers = {}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(BASE + path, data=data, headers=headers,
                                 method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", "replace")
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", "replace")[:500]
    except Exception as e:
        return None, "ERR: " + str(e)[:200]

def loaded_state():
    st, txt = http("GET", "/v1/models", timeout=10)
    if st != 200:
        return None
    try:
        for m in json.loads(txt).get("data", []):
            if m.get("id") == MODEL_ID:
                return bool(m.get("loaded"))
    except Exception:
        return None
    return None

out["loaded_before"] = loaded_state()

# 1) Discover Studio's own API surface from its OpenAPI spec (read-only)
load_paths = []
st, spec_txt = http("GET", "/openapi.json", timeout=20)
if st == 200:
    try:
        spec = json.loads(spec_txt)
        for path, ops in (spec.get("paths") or {}).items():
            low = path.lower()
            if ("load" in low and "unload" not in low and "download" not in low
                    and "post" in ops):
                load_paths.append(path)
        out["openapi_paths_total"] = len(spec.get("paths") or {})
    except Exception as ex:
        out["steps"].append("spec parse error: " + str(ex)[:120])
out["load_paths_found"] = load_paths

# 2) Try the discovered load endpoint(s) with the model id
tried = []
for path in load_paths[:3]:
    body = {"model": MODEL_ID, "model_id": MODEL_ID, "id": MODEL_ID}
    st, txt = http("POST", path, body=body, timeout=120)
    tried.append({"path": path, "status": st, "reply": txt[:200]})
    if loaded_state():
        break
out["load_attempts"] = tried

# 3) Fallback: a 1-token chat completion, which forces a load on
#    llama.cpp-style servers if no load endpoint worked
if not loaded_state():
    st, txt = http("POST", "/v1/chat/completions", body={
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": "ping"}],
        "max_tokens": 1,
    }, timeout=600)
    out["chat_ping"] = {"status": st, "reply": txt[:200]}

# 4) Poll until loaded (weights are ~39 GB; allow up to ~8 minutes)
deadline = time.time() + 480
state = loaded_state()
while state is not True and time.time() < deadline:
    time.sleep(10)
    state = loaded_state()
out["loaded_after"] = state

# 5) Evidence from the newest server log: the launch parameters actually used
pat = re.compile(r"32768|n_ctx|ctx_size|offload|n_gpu_layers|gpu_layers", re.I)
hits = []
srv_dir = os.path.join(STUDIO, "logs", "server")
try:
    files = [os.path.join(srv_dir, f) for f in os.listdir(srv_dir)
             if f.lower().endswith(".log")]
    files.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    if files:
        with open(files[0], "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if pat.search(line):
                    hits.append(line.strip()[:200])
                if len(hits) >= 20:
                    break
except Exception as ex:
    out["steps"].append("log read error: " + str(ex)[:120])
out["launch_evidence"] = hits

print(json.dumps(out, indent=1))
