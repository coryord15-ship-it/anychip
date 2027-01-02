import subprocess
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
ENV = ("/usr/bin/cmake -E env "
 "PYTHONPATH=~/src/rocm-libraries-1010lt/projects/hipblaslt/tensilelite:~/hipblaslt-1010-build/tensilelite/rocisa/rocisa/.. "
 "LD_LIBRARY_PATH=~/hipblaslt-1010-build/tensilelite/rocisa/rocisa:~/hipblaslt-1010-build/tensilelite:~/hipblaslt-1010-build/origami "
 "PATH=/opt/rocm-7.2.4/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -- /usr/bin/python3")
inner = '''
from rocisa import rocIsa
for arch in ("gfx1010", "gfx1100", "gfx1201"):
    try:
        info = rocIsa.getIsaInfo(arch)
        caps = info.getAsmCaps()
        keys = ["v_dot2_f32_f16", "v_dot2c_f32_f16", "v_fma_mix_f32", "v_mad_mix_f32"]
        print(arch, dict((k, caps.get(k)) for k in keys))
    except Exception as e:
        print(arch, "ERR", type(e).__name__, str(e)[:200])
'''
print(run(ENV + " -c " + "'" + inner.replace("'", "'\\''") + "'", timeout=600), flush=True)
print("DONE_STAGE3_JOBH16", flush=True)
