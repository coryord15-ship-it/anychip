#!/usr/bin/env python3
"""Hunt Step 0 recon: print the exact anchor lines in joe-link-linux.py that the
six-tab patch will match on, plus the globals the data function needs."""
import os, re, time
os.nice(10)
F = "~/joe-link/joe-link-linux.py"
def out(s=""): print(s, flush=True)
def hb(m=""): out(f"[hb] {time.strftime('%H:%M:%S')} {m}")

src = open(F).read()
out(f"file len={len(src)} lines={src.count(chr(10))}")
pats = [
    'id="tabHip"', 'id="tabSurvey"', 'id="pageHip"', 'id="pageSurvey"',
    "pageSurvey').style.display", "tabSurvey').className",
    "if(t=='survey') tickSurvey();",
    "tabSurvey').onclick",
    "if(TAB=='survey') tickSurvey();}, 3000);",
    '"/survey"', "_survey_data", "_hip_data",
    "class H(BaseHTTPRequestHandler):",
    "def _progress_bars", "JOBS_DIR", "_history", "def _json",
    'path == "/watch"', 'path == "/hip"',
]
for p in pats:
    n = src.count(p)
    out(f"COUNT {n} :: {p}")
    if 0 < n <= 3:
        for m in re.finditer(re.escape(p), src):
            line_start = src.rfind("\n", 0, m.start()) + 1
            line_end = src.find("\n", m.end())
            out("  LINE: " + src[line_start:line_end][:400])
hb("anchors done")
out("ANCHORS DONE")
