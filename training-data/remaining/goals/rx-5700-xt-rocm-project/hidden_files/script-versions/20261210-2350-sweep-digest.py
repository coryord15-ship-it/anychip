#!/usr/bin/env python3
"""Digest the full sweep log + settle the Firefox popup pref.
1) Parse every RESULT line in screen-full.log, save the set to
   screen-full-results.txt, print a digest (hole ranges per family,
   worst shapes).
2) Check the Linux Firefox profile's prefs.js for
   dom.popup_allowed_events; if missing, write it into user.js.
"""
import subprocess, re, os

def run(cmd, timeout=120, cwd=None):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout, cwd=cwd)
        return r.returncode, r.stdout + r.stderr
    except subprocess.TimeoutExpired:
        return -99, f"HANG after {timeout}s"

WORK = "~/joe-link/gap-probe"
rc, out = run("cat screen-full.log", 60, cwd=WORK)
rows = []
pat = re.compile(r"RESULT M=(\d+) N=(\d+) timed=(\d+) failed=(\d+) defaultTF=([\d.]+) bestTF=([\d.]+) bestIdx=(\d+) bestId=(\w+)")
for line in out.splitlines():
    m = pat.search(line)
    if m:
        M, N, timed, failed, d, b, idx, aid = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4)), float(m.group(5)), float(m.group(6)), int(m.group(7)), m.group(8)
        rows.append((M, N, d, b, b / d if d else 0, idx, aid, failed))
print(f"PARSED {len(rows)} shapes, total failed={sum(r[7] for r in rows)}", flush=True)
with open(os.path.join(WORK, "screen-full-results.txt"), "w") as f:
    for r in sorted(rows, key=lambda x: (x[1], x[0])):
        f.write(f"M={r[0]} N={r[1]} defaultTF={r[2]:.2f} bestTF={r[3]:.2f} ratio={r[4]:.3f} bestIdx={r[5]} bestId={r[6]}\n")

def ranges(ms):
    if not ms:
        return "none"
    ms = sorted(ms)
    out_r, start, prev = [], ms[0], ms[0]
    for x in ms[1:]:
        if x == prev + 128:
            prev = x
        else:
            out_r.append(f"{start}" if start == prev else f"{start}-{prev}")
            start = prev = x
    out_r.append(f"{start}" if start == prev else f"{start}-{prev}")
    return ", ".join(out_r)

for N in (2048, 4096):
    fam = [r for r in rows if r[1] == N]
    big = [r[0] for r in fam if r[4] >= 1.5]
    mid = [r[0] for r in fam if 1.2 <= r[4] < 1.5]
    ok = [r[0] for r in fam if r[4] < 1.05]
    print(f"FAMILY N={N} shapes={len(fam)} ratio>=1.5: {ranges(big)} | 1.2-1.5: {ranges(mid)} | healthy(<1.05): {len(ok)} shapes", flush=True)

worst = sorted(rows, key=lambda x: -x[4])[:8]
for r in worst:
    print(f"WORST M={r[0]} N={r[1]} default={r[2]:.1f} best={r[3]:.1f} ratio={r[4]:.2f}x id={r[6]}", flush=True)

prof = "~/snap/firefox/common/.mozilla/firefox/z6cd1okt.default"
rc, out = run(f"grep -c 'dom.popup_allowed_events' {prof}/prefs.js 2>/dev/null; true", 30)
found = out.strip().splitlines()[-1] if out.strip() else "0"
if found != "0":
    print("FFPREF already in prefs.js (Cory's about:config edit persisted)", flush=True)
else:
    rc, out = run(f"printf 'user_pref(\"dom.popup_allowed_events\", \"\");\\n' >> {prof}/user.js && echo WROTE_USERJS", 30)
    print(out, flush=True)
print("DONE_DIGEST", flush=True)
