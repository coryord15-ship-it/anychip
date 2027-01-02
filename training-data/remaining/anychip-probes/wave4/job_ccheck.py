import subprocess, os, zlib, base64
cpp = zlib.decompress(base64.b64decode('TRAINING_PAYLOAD payloads/73d868b00b2a3d74.b64.txt')).decode()
open(os.path.expanduser('~/wave4/g1/wave4_bench.cpp'), 'w').write(cpp)
pr = subprocess.run("/opt/rocm/bin/hipcc -O2 --offload-arch=gfx1201 -o ~/wave4/g1/wave4_bench ~/wave4/g1/wave4_bench.cpp -lhipblaslt -lamdhip64",
                    shell=True, capture_output=True, text=True)
errs = [l for l in (pr.stdout + pr.stderr).splitlines() if 'error' in l.lower()]
print("rc:", pr.returncode, flush=True)
for l in errs[:15]: print(l, flush=True)
print("CCHECK_DONE", flush=True)
