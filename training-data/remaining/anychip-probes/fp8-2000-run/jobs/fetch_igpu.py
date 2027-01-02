import os, sys
_VENV = os.path.expanduser('~/torch211-venv/bin/python')
if os.path.realpath(sys.prefix) != os.path.realpath(os.path.expanduser('~/torch211-venv')):
    os.execv(_VENV, [_VENV, os.path.abspath(__file__)])
import json
R = json.load(open(os.path.expanduser('~/fp8-2000-run-out/input_gpu1.json')))
print('949 outlier:', R['949']['by_family']['outlier'], 'worst:', R['949']['worst_family'], 'disagree:', R['949']['disagreement'], flush=True)
print('930 any_difference:', R['930']['any_difference'], 'n_kernels per family:', {k: len(v) for k, v in R['930']['kernels_by_family'].items()}, flush=True)
print('930 same kernel all families:', len({tuple(v) for v in R['930']['kernels_by_family'].values()}) == 1, flush=True)
