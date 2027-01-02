import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import subprocess
CHILD = """
import torch
print('count', torch.cuda.device_count(), flush=True)
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i), flush=True)
"""
for mask in ('0', '1', '2', '0,2', '2,0'):
    env = dict(os.environ); env['ROCR_VISIBLE_DEVICES'] = mask; env.pop('HIP_VISIBLE_DEVICES', None)
    p = subprocess.run([sys.executable, '-c', CHILD], capture_output=True, text=True, env=env, timeout=120)
    print(f'mask {mask}: rc {p.returncode} out {p.stdout.strip()[:200]} err {p.stderr.strip()[-120:]}', flush=True)
print('DONE', flush=True)
