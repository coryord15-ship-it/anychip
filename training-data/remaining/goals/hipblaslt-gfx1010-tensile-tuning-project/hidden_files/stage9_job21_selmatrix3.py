import subprocess, os
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job22.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
CHECK = r'''
import tensilelite
import types
import tensilelite.Component
from tensilelite.Components.ComputeStoreVgprs import ComputeStoreVgprsVALU
Base = ComputeStoreVgprsVALU.__bases__[0]
print("base class:", Base.__module__ + "." + Base.__name__)

def stub(emi, swap):
    w = types.SimpleNamespace()
    w.states = types.SimpleNamespace()
    w.states.kernel = {"EnableMatrixInstruction": emi, "SourceSwap": swap}
    w.states.asmCaps = {}
    w.states.archCaps = {}
    return w

print("registered implementations:", sorted(Base.implementations.keys()))
for emi in (False, True):
    for swap in (False, True):
        try:
            inst = Base.find(stub(emi, swap))
            print("EMI=%s SourceSwap=%s -> %s" % (emi, swap, type(inst).__name__ if inst else None))
        except Exception as e:
            print("EMI=%s SourceSwap=%s -> ERROR %r" % (emi, swap, e))
'''
open(os.path.expanduser('~/stage9_recon/selcheck.py'),'w').write(CHECK)
emit(run("cd ~/hipblaslt-1010-build/device-library && " + ENV + " ~/stage9_recon/selcheck.py 2>&1 | tail -n 12"))
print("DONE_STAGE9_JOB22", flush=True)
