import subprocess
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
TL = "~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite"
print(run(f"grep -rn 'def getAsmCaps\\|def.*AsmCaps' {TL}/tensilelite/ --include='*.py' | head -n 6"), flush=True)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
inner = '''
import tensilelite, pkgutil, importlib
found = None
import tensilelite.TensileInstructions as TI
print("module file:", TI.__file__)
names = [n for n in dir(TI) if "cap" in n.lower() or "Cap" in n]
print("cap-ish names:", names)
'''
print(run(ENV + " -c " + "'" + inner.replace("'", "'\\''") + "'", timeout=600), flush=True)
print("DONE_STAGE3_JOBH12", flush=True)
