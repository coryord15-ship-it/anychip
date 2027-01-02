#!/usr/bin/env python3
"""Import Windows Firefox bookmarks into the Linux Firefox profile.
- Locates the Linux profile (plain, snap, or flatpak layouts).
- Refuses to write while Firefox is running.
- Backs up the Linux places.sqlite first.
- Merges under one new folder 'From Windows' in the Bookmarks Menu,
  preserving the Windows folder tree; skips URLs already bookmarked.
- Reuses url_hash/origin data from the Windows DB (hash is a pure
  function of the URL). Transactional: any error = no change.
"""
import glob, os, shutil, sqlite3, subprocess, time, random, string
from urllib.parse import urlparse

def sh(cmd):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    return r.stdout.strip()

print("FIREFOX_PROCS:", sh("pgrep -a firefox || echo none"), flush=True)

win_list = sorted(glob.glob("/mnt/win-c/Users/*/AppData/Roaming/Mozilla/Firefox/Profiles/*/places.sqlite"))
print("WIN:", win_list, flush=True)
cands = []
for pat in ["~/.mozilla/firefox/*/places.sqlite",
            "~/snap/firefox/common/.mozilla/firefox/*/places.sqlite",
            "~/.var/app/org.mozilla.firefox/.mozilla/firefox/*/places.sqlite"]:
    cands += sorted(glob.glob(os.path.expanduser(pat)))
print("LINUX_CANDS:", cands, flush=True)
if not win_list:
    print("ABORT no windows profile"); raise SystemExit(1)
if not cands:
    print("ABORT no linux profile found"); raise SystemExit(2)
if sh("pgrep firefox || echo none") != "none":
    print("ABORT firefox-running"); raise SystemExit(3)

win_src, lin_path = win_list[0], cands[0]
tmp = "/tmp/win-places-%d.sqlite" % os.getpid()
shutil.copy(win_src, tmp)
wcon = sqlite3.connect(tmp); wcon.row_factory = sqlite3.Row

bak = lin_path + ".bak-%d" % int(time.time())
shutil.copy(lin_path, bak)
print("BACKUP:", bak, flush=True)
lcon = sqlite3.connect(lin_path); lcon.row_factory = sqlite3.Row

GUID_CHARS = string.ascii_letters + string.digits + "-_"
def new_guid(cur):
    while True:
        g = "".join(random.choice(GUID_CHARS) for _ in range(12))
        if cur.execute("SELECT 1 FROM moz_bookmarks WHERE guid=?", (g,)).fetchone() is None:
            return g

cur = lcon.cursor()
before = cur.execute("SELECT COUNT(*) FROM moz_bookmarks WHERE type=1").fetchone()[0]
print("LINUX_BEFORE:", before, flush=True)

menu = cur.execute("SELECT id FROM moz_bookmarks WHERE guid='menu________'").fetchone()
menu_id = menu[0] if menu else 3
now_us = int(time.time() * 1_000_000)

def get_place(url):
    row = cur.execute("SELECT id FROM moz_places WHERE url=?", (url,)).fetchone()
    if row:
        return row[0]
    w = wcon.execute("SELECT * FROM moz_places WHERE url=?", (url,)).fetchone()
    origin_id = 1
    if w is not None:
        wo = wcon.execute("SELECT * FROM moz_origins WHERE id=?", (w["origin_id"],)).fetchone()
        if wo is not None:
            lo = cur.execute("SELECT id FROM moz_origins WHERE prefix=? AND host=?",
                             (wo["prefix"], wo["host"])).fetchone()
            if lo:
                origin_id = lo[0]
            else:
                cur.execute("INSERT INTO moz_origins (prefix, host, frecency) VALUES (?,?,?)",
                            (wo["prefix"], wo["host"], wo["frecency"]))
                origin_id = cur.lastrowid
        cur.execute("""INSERT INTO moz_places (url, title, rev_host, visit_count, hidden, typed,
                       frecency, last_visit_date, guid, foreign_count, url_hash, origin_id)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (w["url"], w["title"], w["rev_host"], 0, 0, 0, -1, None,
                     new_guid(cur), 0, w["url_hash"], origin_id))
    else:
        p = urlparse(url)
        rev = (p.hostname or "")[::-1] + "."
        cur.execute("""INSERT INTO moz_places (url, title, rev_host, visit_count, hidden, typed,
                       frecency, last_visit_date, guid, foreign_count, url_hash, origin_id)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
                    (url, None, rev, 0, 0, 0, -1, None, new_guid(cur), 0, 0, origin_id))
    return cur.lastrowid

existing_urls = {r[0] for r in cur.execute(
    "SELECT p.url FROM moz_bookmarks b JOIN moz_places p ON b.fk=p.id WHERE b.type=1").fetchall()}

def add_folder(parent_id, title):
    pos = cur.execute("SELECT COALESCE(MAX(position),-1)+1 FROM moz_bookmarks WHERE parent=?",
                      (parent_id,)).fetchone()[0]
    cur.execute("""INSERT INTO moz_bookmarks (type, fk, parent, position, title, dateAdded,
                   lastModified, guid, syncStatus, syncChangeCounter)
                   VALUES (2, NULL, ?, ?, ?, ?, ?, ?, 0, 0)""",
                (parent_id, pos, title, now_us, now_us, new_guid(cur)))
    return cur.lastrowid

stats = {"folders": 0, "added": 0, "skipped_dupes": 0}
top_id = add_folder(menu_id, "From Windows")
stats["folders"] += 1

wrows = wcon.execute("SELECT * FROM moz_bookmarks ORDER BY parent, position").fetchall()
wkids = {}
for r in wrows:
    wkids.setdefault(r["parent"], []).append(r)
wplaces = {r["id"]: r["url"] for r in wcon.execute("SELECT id, url FROM moz_places").fetchall()}

def walk(win_parent, lin_parent):
    for r in wkids.get(win_parent, []):
        if r["type"] == 2:
            if r["parent"] == 0:
                walk(r["id"], lin_parent)
                continue
            nf = add_folder(lin_parent, r["title"] or "Folder")
            stats["folders"] += 1
            walk(r["id"], nf)
        elif r["type"] == 1:
            url = wplaces.get(r["fk"])
            if not url:
                continue
            if url in existing_urls:
                stats["skipped_dupes"] += 1
                continue
            pid = get_place(url)
            pos = cur.execute("SELECT COALESCE(MAX(position),-1)+1 FROM moz_bookmarks WHERE parent=?",
                              (lin_parent,)).fetchone()[0]
            cur.execute("""INSERT INTO moz_bookmarks (type, fk, parent, position, title, dateAdded,
                           lastModified, guid, syncStatus, syncChangeCounter)
                           VALUES (1, ?, ?, ?, ?, ?, ?, ?, 0, 0)""",
                        (pid, lin_parent, pos, r["title"], r["dateAdded"] or now_us,
                         r["lastModified"] or now_us, new_guid(cur)))
            existing_urls.add(url)
            stats["added"] += 1

wroot = wcon.execute("SELECT id FROM moz_bookmarks WHERE type=2 AND parent=0").fetchone()
walk(wroot[0], top_id)
lcon.commit()
after = cur.execute("SELECT COUNT(*) FROM moz_bookmarks WHERE type=1").fetchone()[0]
print("LINUX_AFTER:", after, flush=True)
print("STATS:", stats, flush=True)
wcon.close(); lcon.close()
os.remove(tmp)
print("DONE_IMPORT_WIN_BOOKMARKS", flush=True)
