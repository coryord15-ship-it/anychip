import sys

SRC = "~/workspace/joe-link/watch-build/joe-link-v19.py"
DST = "~/workspace/joe-link/watch-build/joe-link-v20.py"

with open(SRC, encoding="utf-8") as f:
    lines = f.readlines()

# --- 1. Delete the two comparison page blocks by line range ---
# v0 block: lines 1801..2281 (comment through closing """), plus
# blank 2282. Lovable block: lines 2283..2757 (comment through
# closing """) plus blank 2758. Verify anchors first (1-based).
def L(n):
    return lines[n - 1]

assert L(1801).startswith("# v1.9 comparison page: the v0 design"), L(1801)
assert L(1802).startswith("WATCH_V0_HTML"), L(1802)
assert L(2281).rstrip() == '"""', repr(L(2281))
assert L(2284).startswith("# single file, served on PORT_LOVABLE"), L(2284)
assert L(2285).startswith("WATCH_LOVABLE_HTML"), L(2285)
assert L(2757).rstrip() == '"""', repr(L(2757))
# Delete lines 1801..2758 inclusive (0-based slice 1800:2758).
del lines[1800:2758]

src = "".join(lines)

def rep(old, new, count=1):
    global src
    assert src.count(old) == count, (src.count(old), old[:70])
    src = src.replace(old, new)

# --- 2. Header changelog: add a v2.0 note after the v1.9 block ---
rep("""# Job execution, submit, status and the dashboard on the
# main port are unchanged.
""",
"""# Job execution, submit, status and the dashboard on the
# main port are unchanged.
#
# v2.0 (Dec 9, 2026): the vote is over. Cory picked the
# Gemini design on the main port ("8799/watch is fine"), so
# the v0 (PORT+1) and Lovable (PORT+2) comparison listeners
# and their page payloads are removed. One listener again:
# the main port serves the Gemini page at / and /watch plus
# every endpoint exactly as v1.9 did. /status's file record
# (joe-link-status.json) reports watch_ports as [PORT] only.
""")

# --- 3. VERSION ---
rep('VERSION = "1.9"', 'VERSION = "2.0"')

# --- 4. Port constants: drop the comparison offsets ---
rep("""# v1.9: the comparison-page listeners ride at fixed offsets
# from PORT, so a JOE_LINK_PORT override shifts all three.
PORT_V0 = PORT + 1
PORT_LOVABLE = PORT + 2
""", "")

# --- 5. Handler: drop the per-port page dispatch ---
rep('''    def _watch_page_html(self):
        """Which comparison page this listener serves
        (v1.9): the main port serves the Gemini design,
        PORT_V0 the v0 design, PORT_LOVABLE the Lovable
        recreation. The JSON is the same watch_data() on
        all three."""
        port = self.server.server_port
        if port == PORT_V0:
            return WATCH_V0_HTML
        if port == PORT_LOVABLE:
            return WATCH_LOVABLE_HTML
        return WATCH_HTML

''', "")

# --- 6. do_GET: page route serves WATCH_HTML directly ---
rep("""            elif path in ("/", "/watch"):
                self._send_raw(
                    200, self._watch_page_html().encode("utf-8"),
                    "text/html; charset=utf-8")
            elif self.server.server_port != PORT:
                # The dashboard lives on the main port only.
                self._send(404, {"error": "unknown path"})
            elif path == "/dashboard":""",
"""            elif path in ("/", "/watch"):
                self._send_raw(
                    200, WATCH_HTML.encode("utf-8"),
                    "text/html; charset=utf-8")
            elif path == "/dashboard":""")

# --- 7. do_GET: drop the read-only comparison-port gate ---
rep("""            return
        if self.server.server_port != PORT:
            # v1.9: the comparison listeners are read-only —
            # the page and /watch-data only; the rest 404s.
            if not self._guard():
                return
            self._send(404, {"error": "unknown path"})
            return
        if not self._guard():""",
"""            return
        if not self._guard():""")

# --- 8. do_POST: drop the comparison-port rejection ---
rep("""    def do_POST(self):
        if not self._guard():
            return
        if self.server.server_port != PORT:
            # v1.9: no job control on the comparison ports.
            self._send(404, {"error": "unknown path"})
            return
        path = self.path.split("?")[0]""",
"""    def do_POST(self):
        if not self._guard():
            return
        path = self.path.split("?")[0]""")

# --- 9. Status file: watch_ports reports only the main port ---
rep('"watch_ports": [PORT, PORT_V0, PORT_LOVABLE],',
    '"watch_ports": [PORT],')

# --- 10. main(): drop the extra listeners + vote banner ---
rep("""    # v1.9: the two comparison listeners. A taken comparison
    # port darkens that one page; it never stops the agent —
    # job execution on the main port is the mission.
    extra_srvs = []
    for p in (PORT_V0, PORT_LOVABLE):
        try:
            extra_srvs.append(
                ThreadingHTTPServer((BIND, p), Handler))
        except OSError:
            print(f"  WARNING: port {p} is taken; its watch "
                  "page is dark.", flush=True)
    TOKEN = load_token()""",
"""    TOKEN = load_token()""")

rep("""    print(f"  Watch vote: :{PORT}/watch (Gemini) - "
          f":{PORT_V0}/ (v0) - :{PORT_LOVABLE}/ (Lovable)",
          flush=True)
""", "")

rep("""    print("=" * 60, flush=True)
    for s in extra_srvs:
        threading.Thread(target=s.serve_forever,
                         daemon=True).start()
    try:
        srv.serve_forever()""",
"""    print("=" * 60, flush=True)
    try:
        srv.serve_forever()""")

# --- Sanity: no comparison-port remnants anywhere ---
for bad in ("PORT_V0", "PORT_LOVABLE", "WATCH_V0_HTML",
            "WATCH_LOVABLE_HTML", "_watch_page_html",
            "extra_srvs"):
    assert bad not in src, bad

with open(DST, "w", encoding="utf-8") as f:
    f.write(src)
print("built", DST, len(src), "bytes")
