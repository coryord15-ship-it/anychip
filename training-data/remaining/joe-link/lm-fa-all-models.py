# lm-fa-all-models.py -- apply flashAttention:true to every LM Studio
# concrete model config except the already-done Q3, then verify once
# on the smallest patched model (judge preferred).
# ASCII only. Prints a JSON summary between markers at the end.
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

USER = r"~"
CFG_ROOT = os.path.join(USER, ".lmstudio", ".internal",
                        "user-concrete-model-default-config")
MODELS_ROOT = os.path.join(USER, ".lmstudio", "models")
LMS_EXE = r"C:\Program Files\LM Studio\LM Studio.exe"
LMS_CLI = os.path.join(USER, ".lmstudio", "bin", "lms.exe")
LM = "http://127.0.0.1:1298"
FA_KEY = "llm.load.llama.flashAttention"
Q3_MARKER = "Qwen3-Coder-30B-A3B-Instruct-UD-Q3_K_XL"
DETACHED = 0x00000008 | 0x00000200

summary = {"configs": [], "no_config_models": [], "verify": {}}


def http(base, path, payload=None, timeout=30):
    url = base + path
    if payload is None:
        req = urllib.request.Request(url)
    else:
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def lm_up():
    try:
        http(LM, "/v1/models", timeout=5)
        return True
    except Exception:
        return False


def lm_loaded():
    found = []

    def walk(node):
        if isinstance(node, dict):
            if node.get("state") == "loaded" and "id" in node:
                found.append(node["id"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(http(LM, "/api/v0/models"))
    return found


def ram_free_gb():
    r = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         "(Get-CimInstance Win32_OperatingSystem) | "
         "ForEach-Object { '{0:N1}' -f "
         "($_.FreePhysicalMemory/1MB) }"],
        capture_output=True, text=True, timeout=60)
    try:
        return float((r.stdout or "0").strip().replace(",", ""))
    except ValueError:
        return -1.0


def gpu_mem():
    try:
        r = subprocess.run(
            ["powershell", "-NoProfile", "-Command",
             "$d = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Dedicated Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "$s = (Get-Counter '\\GPU Adapter Memory(*)\\"
             "Shared Usage').CounterSamples | "
             "Measure-Object -Property CookedValue -Sum; "
             "'{0:N0} {1:N0}' -f ($d.Sum/1MB), ($s.Sum/1MB)"],
            capture_output=True, text=True, timeout=45)
        parts = (r.stdout or "").strip().replace(",", "").split()
        if len(parts) >= 2:
            return (float(parts[0]), float(parts[1]))
    except Exception:
        pass
    return None


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def get_fa(fields):
    for f in fields:
        if f.get("key") == FA_KEY:
            return f.get("value")
    return None


# ---------- Phase 1: enumerate + patch ----------
print("=== phase 1: enumerate configs ===", flush=True)
cfg_files = []
for root, dirs, files in os.walk(CFG_ROOT):
    for fn in files:
        if fn.endswith(".gguf.json"):
            cfg_files.append(os.path.join(root, fn))
cfg_files.sort()
print("config files found:", len(cfg_files), flush=True)

# Template FA field entry: copy the exact dict the Q3 config carries
# (written by the proven fix), so new entries match its shape.
template_field = {"key": FA_KEY, "value": True}
for p in cfg_files:
    if Q3_MARKER in p:
        try:
            with open(p, errors="replace") as f:
                q3 = json.load(f)
            for fld in q3.get("load", {}).get("fields", []):
                if fld.get("key") == FA_KEY:
                    template_field = dict(fld)
                    template_field["value"] = True
        except Exception as e:
            print("template read failed:", e, flush=True)
print("template FA field:", template_field, flush=True)

patched_paths = []
for p in cfg_files:
    rel = os.path.relpath(p, CFG_ROOT)
    entry = {"config": rel, "backup": None}
    if Q3_MARKER in p:
        entry["action"] = "skipped-q3-already-done"
        try:
            with open(p, errors="replace") as f:
                cfg = json.load(f)
            entry["fa_before"] = get_fa(
                cfg.get("load", {}).get("fields", []))
            entry["fa_after"] = entry["fa_before"]
        except Exception as e:
            entry["error"] = str(e)
        summary["configs"].append(entry)
        continue
    try:
        with open(p, "rb") as f:
            raw_before = f.read()
        cfg = json.loads(raw_before.decode("utf-8"))
        fields = cfg.setdefault("load", {}).setdefault("fields", [])
        fa_before = get_fa(fields)
        entry["fa_before"] = fa_before
        if fa_before is True:
            entry["action"] = "already-true"
            entry["fa_after"] = True
            summary["configs"].append(entry)
            continue
        # backup first, verify byte-identical
        bak = p + ".bak-20261129"
        if not os.path.exists(bak):
            shutil.copyfile(p, bak)
        with open(bak, "rb") as f:
            bak_bytes = f.read()
        if sha256_bytes(bak_bytes) != sha256_bytes(raw_before):
            entry["action"] = "ABORT-backup-mismatch"
            summary["configs"].append(entry)
            continue
        entry["backup"] = os.path.relpath(bak, CFG_ROOT)
        # patch: set existing field or append template-shaped field
        done = False
        for fld in fields:
            if fld.get("key") == FA_KEY:
                fld["value"] = True
                done = True
        if not done:
            fields.append(dict(template_field))
        with open(p, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)
        # re-read and confirm ONLY the FA field changed value-wise:
        # compare field key->value maps before/after.
        with open(p, errors="replace") as f:
            after = json.load(f)
        before_map = {}
        for fld in json.loads(raw_before.decode("utf-8")).get(
                "load", {}).get("fields", []):
            before_map[fld.get("key")] = fld.get("value")
        after_map = {}
        for fld in after.get("load", {}).get("fields", []):
            after_map[fld.get("key")] = fld.get("value")
        diffs = []
        for k in set(before_map) | set(after_map):
            if before_map.get(k) != after_map.get(k):
                diffs.append(k)
        entry["fa_after"] = get_fa(after.get("load", {}).get(
            "fields", []))
        entry["changed_keys"] = diffs
        if diffs == [FA_KEY] and entry["fa_after"] is True:
            entry["action"] = "patched"
            patched_paths.append(p)
        else:
            entry["action"] = "PATCH-SUSPECT"
    except Exception as e:
        entry["action"] = "ERROR"
        entry["error"] = str(e)
    summary["configs"].append(entry)
    print(entry, flush=True)

# ---------- Phase 1b: models with no config ----------
print("=== phase 1b: models without configs ===", flush=True)
cfg_names = {os.path.basename(p) for p in cfg_files}
ggufs = []
for root, dirs, files in os.walk(MODELS_ROOT):
    for fn in files:
        if fn.endswith(".gguf"):
            ggufs.append(os.path.join(root, fn))
for g in sorted(ggufs):
    if os.path.basename(g) + ".json" not in cfg_names:
        summary["no_config_models"].append(
            os.path.relpath(g, MODELS_ROOT))
print("no-config models:", summary["no_config_models"], flush=True)

# ---------- Phase 2: verify on smallest patched ----------
print("=== phase 2: verification ===", flush=True)
v = summary["verify"]
target_cfg = None
for p in patched_paths:
    if "qwen3-vl-8b" in p.lower():
        target_cfg = p
        break
if target_cfg is None and patched_paths:
    # smallest by sibling gguf size if discoverable, else first
    def gguf_size(cfgp):
        stem = os.path.basename(cfgp)[:-len(".json")]
        hits = [g for g in ggufs if os.path.basename(g) == stem]
        return os.path.getsize(hits[0]) if hits else 1 << 62
    target_cfg = sorted(patched_paths, key=gguf_size)[0]
v["target_config"] = (os.path.relpath(target_cfg, CFG_ROOT)
                      if target_cfg else None)

if not lm_up():
    p = subprocess.Popen([LMS_EXE, "--run-as-service"],
                         creationflags=DETACHED, close_fds=True)
    print("launched LM Studio pid", p.pid, flush=True)
    for i in range(36):
        if lm_up():
            break
        time.sleep(5)
v["lm_up"] = lm_up()

if target_cfg and v["lm_up"]:
    # resolve model id from LM's model list
    stem = os.path.basename(target_cfg)[:-len(".json")]
    model_dir = os.path.basename(os.path.dirname(target_cfg))
    publisher = os.path.basename(os.path.dirname(
        os.path.dirname(target_cfg)))
    ids = []
    try:
        data = http(LM, "/api/v0/models")

        def walk_ids(node):
            if isinstance(node, dict):
                if "id" in node and isinstance(node["id"], str):
                    ids.append(node["id"])
                for val in node.values():
                    walk_ids(val)
            elif isinstance(node, list):
                for val in node:
                    walk_ids(val)
        walk_ids(data)
    except Exception as e:
        v["id_lookup_error"] = str(e)
    mid = None
    for cand in ids:
        cl = cand.lower()
        if model_dir.lower() in cl or stem.lower().replace(
                ".gguf", "") in cl:
            mid = cand
            break
    if mid is None:
        mid = publisher + "/" + model_dir
    v["model_id"] = mid
    loaded0 = []
    try:
        loaded0 = lm_loaded()
    except Exception:
        pass
    gpu = gpu_mem()
    ram = ram_free_gb()
    v["gate"] = {"loaded_before": loaded0, "ram_free_gb": ram,
                 "gpu_mb": gpu}
    print("gate:", v["gate"], flush=True)
    if not loaded0 and ram > 8.0 and gpu and gpu[1] <= 400.0:
        try:
            r = http(LM, "/v1/chat/completions",
                     {"model": mid,
                      "messages": [{"role": "user",
                                    "content": "Say OK."}],
                      "max_tokens": 4, "temperature": 0},
                     timeout=1200)
            v["jit_load"] = "ok"
            time.sleep(3)
            ps = subprocess.run(
                ["powershell", "-NoProfile", "-Command",
                 "Get-CimInstance Win32_Process | Where-Object "
                 "{ $_.Name -eq 'llama-server.exe' } | "
                 "ForEach-Object { $_.CommandLine }"],
                capture_output=True, text=True, timeout=60)
            cmdline = (ps.stdout or "").strip()
            v["spawn_flash_attn_on"] = "--flash-attn on" in cmdline
            v["spawn_cmdline"] = cmdline[:600]
            r2 = http(LM, "/v1/chat/completions",
                      {"model": mid,
                       "messages": [{"role": "user", "content":
                                     "In one sentence, what is a "
                                     "binary search tree?"}],
                       "max_tokens": 60, "temperature": 0},
                      timeout=600)
            v["prompt_reply_ok"] = bool(
                r2.get("choices"))
            print("verify:", v, flush=True)
        except Exception as e:
            v["error"] = str(e)
    else:
        v["error"] = "gate not clean -- load skipped"
    # unload no matter what
    try:
        if os.path.exists(LMS_CLI):
            subprocess.run([LMS_CLI, "unload", "--all"],
                           capture_output=True, text=True, timeout=120)
        time.sleep(3)
        v["loaded_after"] = lm_loaded()
    except Exception as e:
        v["unload_error"] = str(e)
else:
    v["error"] = "no patched target or LM down"

print("final GPU:", gpu_mem(), "RAM free:", ram_free_gb(),
      flush=True)
print("SUMMARY_JSON_BEGIN", flush=True)
print(json.dumps(summary, indent=1), flush=True)
print("SUMMARY_JSON_END", flush=True)
print("LM-FA-ALL-MODELS DONE", flush=True)
