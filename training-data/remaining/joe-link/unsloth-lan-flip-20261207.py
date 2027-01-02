import os, json, sqlite3, time

STUDIO = r"~\.unsloth\studio"
DB = os.path.join(STUDIO, "studio.db")
KEY = "lan_access_auto_start"          # the switch Cory approved flipping
SIBLING = "remote_access_auto_start"   # the public-tunnel switch: DO NOT TOUCH
out = {}

stamp = time.strftime("%Y%m%d-%H%M%S")
bdir = os.path.join(STUDIO, "backup-" + stamp + "-lanflip")
os.makedirs(bdir, exist_ok=True)

# 1) Consistent backup of studio.db via SQLite's backup API (source read-only)
src = sqlite3.connect("file:" + DB.replace("\\", "/") + "?mode=ro", uri=True)
dst_path = os.path.join(bdir, "studio.db")
dst = sqlite3.connect(dst_path)
src.backup(dst)
dst.close()
src.close()
out["backup_path"] = dst_path.replace(r"~", "~")
out["backup_size"] = os.path.getsize(dst_path)

# 2) Read current values of the two switch keys
con = sqlite3.connect(DB, timeout=30)
cur = con.cursor()

def get(k):
    return cur.execute(
        "SELECT value_json FROM app_settings WHERE key=?", (k,)).fetchone()

before_row = get(KEY)
sib_before_row = get(SIBLING)
before = before_row[0] if before_row else None
sib_before = sib_before_row[0] if sib_before_row else None
out["before"] = before
out["sibling_before"] = sib_before

# 3) Compute the ON value, mirroring the stored format
cur_val = (before or "").strip()
if cur_val.lower() == "false":
    new_val = "true"
elif cur_val == '"false"':
    new_val = '"true"'
elif cur_val == "0":
    new_val = "1"
elif cur_val.lower() in ("true", '"true"', "1"):
    new_val = cur_val  # already on; no write needed
else:
    new_val = cur_val
    try:
        obj = json.loads(cur_val)
        if isinstance(obj, dict):
            hit = False
            for f in ("enabled", "on", "value", "auto_start", "autoStart"):
                if f in obj:
                    obj[f] = True
                    hit = True
            if not hit:
                obj["enabled"] = True
            new_val = json.dumps(obj)
        elif isinstance(obj, bool):
            new_val = "true"
    except Exception:
        new_val = cur_val
out["new_value"] = new_val

# 4) The flip: one row, one column, nothing else
if before_row and new_val != cur_val:
    cur.execute(
        "UPDATE app_settings SET value_json=?, "
        "updated_at=strftime('%Y-%m-%d %H:%M:%S','now') WHERE key=?",
        (new_val, KEY))
    con.commit()
    out["rows_changed"] = cur.rowcount
else:
    out["rows_changed"] = 0

# 5) Verify: target row now ON, sibling row byte-identical to before
after_row = get(KEY)
sib_after_row = get(SIBLING)
out["after"] = after_row[0] if after_row else None
out["sibling_after"] = sib_after_row[0] if sib_after_row else None
out["sibling_unchanged"] = (sib_before == (sib_after_row[0] if sib_after_row else None))
con.close()

print(json.dumps(out, indent=1))
