import os, re, json, time, urllib.request, urllib.error

BASE = "http://127.0.0.1:8888"
MODEL_ID = "AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF"
MODEL_DIR = r"~\.lmstudio\models\AtomicChat\Qwen4-35B-A3B-Uncensored-GGUF"
STUDIO = r"~\.unsloth\studio"
out = {}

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

# 1) The exact GGUF file(s) in the model's folder (skip the vision projector)
ggufs = []
try:
    for fn in sorted(os.listdir(MODEL_DIR)):
        if fn.lower().endswith(".gguf") and "mmproj" not in fn.lower():
            ggufs.append(os.path.join(MODEL_DIR, fn))
except Exception as ex:
    out["list_error"] = str(ex)[:150]
out["gguf_files"] = [g.replace(r"~", "~") for g in ggufs]

# 2) POST /api/inference/load with model_path: file first, folder as fallback
attempts = []
candidates = ggufs[:1] + [MODEL_DIR]
for cand in candidates:
    if loaded_state():
        break
    st, txt = http("POST", "/api/inference/load",
                   body={"model_path": cand}, timeout=180)
    attempts.append({"model_path": cand.replace(r"~", "~"),
                     "status": st, "reply": txt[:250]})
out["load_attempts"] = attempts

# 3) Poll until loaded (~8 minutes max)
deadline = time.time() + 480
state = loaded_state()
while state is not True and time.time() < deadline:
    time.sleep(10)
    state = loaded_state()
out["loaded_after"] = state

# 4) Launch evidence from the newest server log
pat = re.compile(r"32768|n_ctx|ctx_size|offload|n_gpu_layers|gpu_layers|"
                 r"llama-server.*-c |model loaded|load.*success", re.I)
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
                    hits.append(line.strip()[:220])
                if len(hits) >= 20:
                    break
except Exception as ex:
    out["log_error"] = str(ex)[:120]
out["launch_evidence"] = hits

print(json.dumps(out, indent=1))
