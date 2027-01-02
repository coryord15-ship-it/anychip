#!/usr/bin/env python3
"""Read the Linux Firefox profile's bookmarks: count them, list the
top-level folders, and write a Netscape-format HTML export (importable
by Firefox on Windows) to ~/firefox-bookmarks-export.html.
Reads a COPY of places.sqlite so a running Firefox can't lock us out.
"""
import subprocess

def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

rc, out = run("""python3 - <<'EOF'
import glob, os, shutil, sqlite3, html

profs = sorted(glob.glob(os.path.expanduser('~/.mozilla/firefox/*.default*')))
print('PROFILES:', profs)
src = None
for p in profs:
    cand = os.path.join(p, 'places.sqlite')
    if os.path.exists(cand):
        src = cand
        break
print('PLACES:', src)
if not src:
    print('NO_PLACES_DB')
    raise SystemExit

tmp = '/tmp/places-copy.sqlite'
shutil.copy(src, tmp)
con = sqlite3.connect(tmp)
cur = con.cursor()
n = cur.execute("SELECT COUNT(*) FROM moz_bookmarks WHERE type=1").fetchone()[0]
print('BOOKMARK_COUNT:', n)
folders = cur.execute("SELECT id, title FROM moz_bookmarks WHERE type=2 AND parent=0").fetchall()
print('ROOTS:', folders)
top = cur.execute("""SELECT b.title FROM moz_bookmarks b WHERE b.type=2 AND b.parent IN
  (SELECT id FROM moz_bookmarks WHERE type=2 AND parent=0) ORDER BY b.title""").fetchall()
print('TOP_FOLDERS:', [t[0] for t in top][:20])

rows = cur.execute("""SELECT b.id, b.type, b.parent, b.title, p.url
  FROM moz_bookmarks b LEFT JOIN moz_places p ON b.fk = p.id ORDER BY b.parent, b.position""").fetchall()
kids = {}
for r in rows:
    kids.setdefault(r[2], []).append(r)

out = ['<!DOCTYPE NETSCAPE-Bookmark-file-1>', '<META HTTP-EQUIV="Content-Type" CONTENT="text/html; charset=UTF-8">', '<TITLE>Bookmarks</TITLE>', '<H1>Bookmarks</H1>', '<DL><p>']
def emit(parent, depth):
    for (bid, typ, par, title, url) in kids.get(parent, []):
        pad = '  ' * depth
        if typ == 2:
            out.append(f'{pad}<DT><H3>{html.escape(title or "")}</H3>')
            out.append(f'{pad}<DL><p>')
            emit(bid, depth + 1)
            out.append(f'{pad}</DL><p>')
        elif typ == 1 and url:
            out.append(f'{pad}<DT><A HREF="{html.escape(url, quote=True)}">{html.escape(title or url)}</A>')
root_id = folders[0][0] if folders else 0
emit(root_id, 0)
out.append('</DL><p>')
dest = os.path.expanduser('~/firefox-bookmarks-export.html')
open(dest, 'w').write('\n'.join(out))
print('EXPORT:', dest, os.path.getsize(dest), 'bytes')
EOF""")
print(out, flush=True)
print("DONE_FF_BOOKMARKS", flush=True)
