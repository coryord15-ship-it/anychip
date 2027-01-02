import json, os
d = json.load(open(os.path.expanduser('~/fp8-2000-run-out/why2_w28.json')))
print('LOG ARM STDERR:', repr(d['oom_reset_log']['stderr_tail']))
print('OOM_RESET STDERR:', repr(d['oom_reset']['stderr_tail']))
print('DONE')
