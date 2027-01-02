import os, json, sqlite3, time

STUDIO = r"~\.unsloth\studio"
DB = os.path.join(STUDIO, "studio.db")
out = {"applied": {}, "skipped": {}}

stamp = time.strftime("%Y%m%d-%H%M%S")
bdir = os.path.join(STUDIO, "backup-" + stamp + "-optpack")
os.makedirs(bdir, exist_ok=True)

# 1) Consistent backup FIRST (read-only source, SQLite backup API)
src = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
dst_path = os.path.join(bdir, "studio.db")
dst = sqlite3.connect(dst_path)
src.backup(dst)
dst.close()
src.close()
out["backup_path"] = dst_path.replace(r"~", "~")
out["backup_size"] = os.path.getsize(dst_path)

con = sqlite3.connect(DB, timeout=30)
cur = con.cursor()

def get(tbl, key):
    r = cur.execute("SELECT value_json FROM " + tbl + " WHERE key=?",
                    (key,)).fetchone()
    return r[0] if r else None

def put(tbl, key, value):
    cur.execute(
        "UPDATE " + tbl + " SET value_json=?, "
        "updated_at=strftime('%Y-%m-%d %H:%M:%S','now') WHERE key=?",
        (value, key))
    return cur.rowcount

# 2) Per-model load override: context 16384 -> 32768, gpu_layers 18 -> 22.
#    Abort this change unless the stored values match expectations exactly.
ovr_raw = get("app_settings", "openai_api_auto_switch_overrides")
try:
    ovr = json.loads(ovr_raw)
    matches = [k for k in ovr if "Qwen4-35B-A3B-Uncensored" in k]
    if len(matches) != 1:
        out["skipped"]["override"] = "expected 1 model entry, found %d" % len(matches)
    else:
        entry = ovr[matches[0]]
        before = dict(entry)
        if entry.get("custom_context_length") != 16384:
            out["skipped"]["override_ctx"] = "ctx was %r, not 16384" % entry.get(
                "custom_context_length")
        else:
            entry["custom_context_length"] = 32768
        if entry.get("gpu_layers") != 18:
            out["skipped"]["override_layers"] = "gpu_layers was %r, not 18" % entry.get(
                "gpu_layers")
        else:
            entry["gpu_layers"] = 22
        if "override_ctx" not in out["skipped"] or "override_layers" not in out["skipped"]:
            if put("app_settings", "openai_api_auto_switch_overrides",
                   json.dumps(ovr)):
                out["applied"]["override"] = {"before": before,
                                              "after": dict(entry)}
except Exception as ex:
    out["skipped"]["override"] = "ERROR: " + str(ex)[:150]

# 3) VRAM budget fraction 0.8 -> 0.85
vram = get("app_settings", "vram_budget_fraction")
if vram is not None and vram.strip() == "0.8":
    if put("app_settings", "vram_budget_fraction", "0.85"):
        out["applied"]["vram_budget_fraction"] = {"before": "0.8", "after": "0.85"}
else:
    out["skipped"]["vram_budget_fraction"] = "was %r, not 0.8" % vram

# 4) Global reply cap: inferenceParams.maxTokens 16384 -> 8192
ip_raw = get("chat_settings", "inferenceParams")
try:
    ip = json.loads(ip_raw)
    if ip.get("maxTokens") in (16384, 16384.0):
        ip["maxTokens"] = 8192.0
        if put("chat_settings", "inferenceParams", json.dumps(ip)):
            out["applied"]["maxTokens"] = {"before": 16384, "after": 8192}
    else:
        out["skipped"]["maxTokens"] = "was %r, not 16384" % ip.get("maxTokens")
except Exception as ex:
    out["skipped"]["maxTokens"] = "ERROR: " + str(ex)[:150]

# 5) Reasoning effort xhigh -> high
re_raw = get("chat_settings", "reasoningEffort")
if re_raw is not None and re_raw.strip() == '"xhigh"':
    if put("chat_settings", "reasoningEffort", '"high"'):
        out["applied"]["reasoningEffort"] = {"before": "xhigh", "after": "high"}
else:
    out["skipped"]["reasoningEffort"] = "was %r, not xhigh" % re_raw

con.commit()

# 6) Verify: re-read every touched key and report the stored state
out["verify"] = {
    "override": get("app_settings", "openai_api_auto_switch_overrides"),
    "vram_budget_fraction": get("app_settings", "vram_budget_fraction"),
    "inferenceParams": get("chat_settings", "inferenceParams"),
    "reasoningEffort": get("chat_settings", "reasoningEffort"),
    "lan_access_auto_start": get("app_settings", "lan_access_auto_start"),
    "remote_access_auto_start": get("app_settings", "remote_access_auto_start"),
}
con.close()

print(json.dumps(out, indent=1))
