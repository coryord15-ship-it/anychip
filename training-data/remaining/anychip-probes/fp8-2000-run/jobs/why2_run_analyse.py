import subprocess, os, sys
job = os.path.expanduser('~/joe-link/jobs/20270101-114126-why2-cap-analyse2/job.py')
py = os.path.expanduser('~/torch211-venv/bin/python')
r = subprocess.run([py, job], capture_output=True, text=True, timeout=1100)
print('RC', r.returncode)
print('STDOUT tail:', r.stdout[-1500:])
print('STDERR tail:', r.stderr[-1500:])
print('DONE')
