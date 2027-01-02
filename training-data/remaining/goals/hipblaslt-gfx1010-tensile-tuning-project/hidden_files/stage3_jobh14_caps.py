import subprocess
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
inner = '''
try:
    from rocisa import rocIsa
    names = [n for n in dir(rocIsa) if "cap" in n.lower() or "Cap" in n or "isa" in n.lower()]
    print("rocIsa cap-ish:", names[:30])
except Exception as e:
    print("import err:", e)
try:
    from tensilelite.TensileInstructions.Instructions import getAsmCaps
    print("found getAsmCaps in TensileInstructions.Instructions")
except Exception as e:
    print("TI import err:", e)
import tensilelite, os
print("tensilelite pkg:", os.path.dirname(tensilelite.__file__))
import glob
print([os.path.basename(p) for p in glob.glob(os.path.dirname(tensilelite.__file__) + "/TensileInstructions*")])
'''
print(run(ENV + " -c " + "'" + inner.replace("'", "'\\''") + "'", timeout=600), flush=True)
print("DONE_STAGE3_JOBH14", flush=True)
