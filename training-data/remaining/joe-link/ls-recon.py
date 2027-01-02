import hashlib, re
P = '~/joe-link/joe-link-linux.py'
src = open(P).read()
lines = src.split(chr(10))
print('SHA', hashlib.sha256(src.encode()).hexdigest(), 'SIZE', len(src), 'LINES', len(lines))
pats = ['def ', 'class ', 'current_job', '_activity', '_grid_types', '_livetest',
        '[hb', 'hb ', 'heartbeat', 'output_tail', 'self.jobs', 'JOBS', 'job_id',
        '_GRID_LABELS', '_GRID_SHORT', 'activity.json', 'ACTIVITY']
for i, ln in enumerate(lines):
    s = ln.strip()
    if any(p in ln for p in pats) and not s.startswith('#'):
        print(str(i + 1) + '|' + ln[:150])
