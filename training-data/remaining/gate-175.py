import json, re, sys, pathlib

def audit(pkg, jobfile):
    d = pathlib.Path(pkg)
    fails = []
    files = sorted(p.name for p in d.iterdir() if p.is_file())
    if files != ['JOB-%s.json' % jobfile, 'TRELLIS-AMD-RUN.bat', 'TRELLIS-AMD-RUN.ps1']:
        fails.append('file-set: %s' % files)
    checks = {}
    for name in ['TRELLIS-AMD-RUN.ps1', 'TRELLIS-AMD-RUN.bat']:
        data = (d / name).read_bytes()
        nonascii = sum(1 for b in data if b > 127)
        checks[name + ' nonascii'] = nonascii
        if nonascii: fails.append('%s: %d non-ASCII bytes' % (name, nonascii))
    ps1 = (d / 'TRELLIS-AMD-RUN.ps1').read_text()
    bat = (d / 'TRELLIS-AMD-RUN.bat').read_text()
    # $var: trap audit - hits must be ${...}-delimited or $env:
    hits = []
    for i, line in enumerate(ps1.splitlines(), 1):
        for m in re.finditer(r'\$[A-Za-z_][A-Za-z0-9_]*:', line):
            if not line[max(0, m.start()-1):m.start()] == '{':
                hits.append((i, m.group(0)))
    bad_hits = [h for h in hits if h[1] != '$env:']
    checks['ps1 $var: raw hits'] = len(hits); checks['ps1 $var: bad hits'] = len(bad_hits)
    if bad_hits: fails.append('ps1 $var: trap hits %s' % bad_hits)
    if re.search(r'(?im)^\s*pause\b', bat): fails.append('bat contains pause')
    checks['bat pause'] = 0
    if ps1.count('{') != ps1.count('}'): fails.append('ps1 brace imbalance %d/%d' % (ps1.count('{'), ps1.count('}')))
    if ps1.count('(') != ps1.count(')'): fails.append('ps1 paren imbalance')
    checks['ps1 braces'] = ps1.count('{')
    try:
        j = json.loads((d / ('JOB-%s.json' % jobfile)).read_text())
        checks['job_id'] = j['job_id']; checks['type'] = j['type']
    except Exception as e:
        fails.append('job json: %s' % e)
    if 'results.json' not in ps1: fails.append('ps1 never writes results.json')
    if 'exit 0' not in ps1: fails.append('ps1 has no exit 0 path')
    return checks, fails

for pkg, jf in [('~/workspace/trellis-fetch-elf-anim-20261031', '169'),
                ('~/workspace/trellis-fetch-dwarf-rigged-20261031', '175')]:
    c, f = audit(pkg, jf)
    print(pkg)
    for k, v in c.items(): print('   ', k, '=', v)
    print('    FAILURES:', f if f else 'none')
