import subprocess, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=600):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
BM="~/hipblaslt-1010-build/device-library/CMakeFiles/tensilelite-device-libraries.dir/build.make"
full = run(f"cat {BM}")
open(os.path.expanduser('~/stage2-seed/device-libraries-build.make'),'w').write(full)
lines=[l for l in full.splitlines() if 'tensilelite' in l or 'env ' in l]
print("HB lines", len(lines), flush=True)
for l in lines:
    print(l[:3000], flush=True)
print("DONE_STAGE2_JOBC", flush=True)
