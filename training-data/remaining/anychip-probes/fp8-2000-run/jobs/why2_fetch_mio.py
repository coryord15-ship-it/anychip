import subprocess, os
W = os.path.expanduser('~/why-phase/conv')
print(open(f'{W}/mb.log').read()[-1800:])
print('=== header sigs ===')
h = open('/opt/rocm/include/miopen/miopen.h').read()
import re
for fn in ('miopenConvolutionForwardGetWorkSpaceSize', 'miopenFindConvolutionForwardAlgorithm',
           'miopenInitConvolutionDescriptor', 'miopenConvolutionForwardGetSolutionCount',
           'miopenFindConvolutionForwardAlgorithmEx'):
    for m in re.finditer(re.escape(fn), h):
        s = max(0, m.start()-200)
        print(h[s:m.start()+len(fn)+260].replace('\n', ' ')[:430]); print('---')
        break
print('DONE')
