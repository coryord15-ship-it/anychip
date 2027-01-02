import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=3000):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
LOG = os.path.expanduser('~/stage9_recon/job25.txt')
def emit(s):
    with open(LOG,'a') as fh: fh.write(s + "\n")
    print(s, flush=True)
SITE = r'''
import sys, os, traceback, threading
def _hook(t, v, tb):
    try:
        with open(os.path.expanduser("~/stage9-proof/err_%d.txt" % os.getpid()), "a") as fh:
            traceback.print_exception(t, v, tb, file=fh)
    except Exception:
        pass
    sys.__excepthook__(t, v, tb)
sys.excepthook = _hook
def _thook(args):
    _hook(args.exc_type, args.exc_value, args.exc_traceback)
threading.excepthook = _thook
try:
    import tensilelite.Component as _C
    _orig_find = _C.ComputeStoreVgprs.find.__func__
    def _find(cls, writer, debug=False, *a, **k):
        res = _orig_find(writer, debug, *a, **k)
        try:
            kern = writer.states.kernel
            with open(os.path.expanduser("~/stage9-proof/find_calls.txt"), "a") as fh:
                fh.write("pid=%d EMI=%s SS=%s -> %s\n" % (os.getpid(), kern.get("EnableMatrixInstruction"), kern.get("SourceSwap"), type(res).__name__ if res else None))
        except Exception:
            pass
        return res
    _C.ComputeStoreVgprs.find = classmethod(_find)
except Exception as e:
    try:
        with open(os.path.expanduser("~/stage9-proof/site_err.txt"), "a") as fh:
            fh.write("wrap failed: %r\n" % (e,))
    except Exception:
        pass
'''
os.makedirs(os.path.expanduser('~/stage9_site'), exist_ok=True)
open(os.path.expanduser('~/stage9_site/sitecustomize.py'),'w').write(SITE)
emit(run("rm -f ~/stage9-proof/err_*.txt ~/stage9-proof/find_calls.txt ~/stage9-proof/site_err.txt"))
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/stage9_site:~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
emit("=== instrumented create-library ===")
emit(run("rm -rf ~/stage9-proof/lib-out2 && cd ~/hipblaslt-1010-build/device-library && timeout 2700 " + ENV + " -m tensilelite create-library --architecture=gfx1010 --cxx-compiler=/opt/rocm-7.2.4/bin/amdclang++ --disable-asm-comments ~/stage7-fp16-seed ~/stage9-proof/lib-out2 HIP > ~/stage9-proof/createlib2.log 2>&1; echo EXIT=$?; grep -c 'error 3' ~/stage9-proof/createlib2.log; tail -n 4 ~/stage9-proof/createlib2.log | cut -c1-200", timeout=2900))
emit("=== find calls ===")
emit(run("cat ~/stage9-proof/find_calls.txt 2>/dev/null | sort | uniq -c | head; cat ~/stage9-proof/site_err.txt 2>/dev/null"))
emit("=== worker errors ===")
emit(run("ls ~/stage9-proof/err_*.txt 2>/dev/null; for f in ~/stage9-proof/err_*.txt; do echo \"--- $f\"; head -30 \"$f\"; done 2>/dev/null | head -60"))
print("DONE_STAGE9_JOB25", flush=True)
