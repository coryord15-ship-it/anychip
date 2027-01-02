#!/usr/bin/env python3
"""Grab the WINDOWS Firefox bookmarks from the read-only /mnt/win-c mount,
and the Linux ones too. Single-level script (no nested heredocs).
Writes HTML exports to ~/win-firefox-bookmarks.html and
~/linux-firefox-bookmarks.html and prints counts + top folders.
"""
import glob, os, shutil, sqlite3, html

def export_places(src, dest):
    tmp = "/tmp/places-%d.sqlite" % os.getpid()
    shutil.copy(src, tmp)
    con = sqlite3.connect(tmp)
    cur = con.cursor()
    n = cur.execute("SELECT COUNT(*) FROM moz_bookmarks WHERE type=1").fetchone()[0]
    roots = cur.execute("SELECT id, title FROM moz_bookmarks WHERE type=2 AND parent=0").fetchall()
    rows = cur.execute("SELECT b.id, b.type, b.parent, b.title, p.url FROM moz_bookmarks b LEFT JOIN moz_places p ON b.fk = p.id ORDER BY b.parent, b.position").fetchall()
    con.close()
    os.remove(tmp)
    kids = {}
    for r in rows:
        kids.setdefault(r[2], []).append(r)
    lines = ['<!DOCTYPE NETSCAPE-Bookmark-file-1>',
             '<META HTTP-EQUIV="Content-Type" CONTENT="text/html; charset=UTF-8">',
             '<TITLE>Bookmarks</TITLE>', '<H1>Bookmarks</H1>', '<DL><p>']
    def emit(parent, depth):
        for (bid, typ, par, title, url) in kids.get(parent, []):
            pad = "  " * depth
            if typ == 2:
                lines.append(pad + "<DT><H3>" + html.escape(title or "") + "</H3>")
                lines.append(pad + "<DL><p>")
                emit(bid, depth + 1)
                lines.append(pad + "</DL><p>")
            elif typ == 1 and url:
                lines.append(pad + '<DT><A HREF="' + html.escape(url, quote=True) + '">' + html.escape(title or url) + "</A>")
    if roots:
        emit(roots[0][0], 0)
    lines.append("</DL><p>")
    open(dest, "w").write("\n".join(lines))
    return n, os.path.getsize(dest)

win = sorted(glob.glob("/mnt/win-c/Users/*/AppData/Roaming/Mozilla/Firefox/Profiles/*/places.sqlite"))
print("WIN_PROFILES:", win, flush=True)
for w in win:
    try:
        n, sz = export_places(w, os.path.expanduser("~/win-firefox-bookmarks.html"))
        print(f"WIN_BOOKMARKS: {n} exported {sz} bytes from {w}", flush=True)
    except Exception as e:
        print("WIN_FAIL:", w, repr(e), flush=True)

lin = sorted(glob.glob(os.path.expanduser("~/.mozilla/firefox/*/places.sqlite")))
print("LINUX_PROFILES:", lin, flush=True)
for l in lin:
    try:
        n, sz = export_places(l, os.path.expanduser("~/linux-firefox-bookmarks.html"))
        print(f"LINUX_BOOKMARKS: {n} exported {sz} bytes from {l}", flush=True)
    except Exception as e:
        print("LINUX_FAIL:", l, repr(e), flush=True)

print("DONE_GRAB_BOOKMARKS", flush=True)
