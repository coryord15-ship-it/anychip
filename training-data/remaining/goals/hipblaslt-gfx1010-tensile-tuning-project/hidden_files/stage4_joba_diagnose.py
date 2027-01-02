import subprocess, base64, os
for pat in ['[l]lama-server','[g]gml-rpc-server','[l]lama-bench','[l]lama-cli']:
    subprocess.run(['pkill','-f',pat], capture_output=True)
def run(cmd, timeout=900):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print("HB diag start", flush=True)
os.makedirs(os.path.expanduser('~/stage4'), exist_ok=True)
open(os.path.expanduser('~/stage4/diag.sh'),'wb').write(base64.b64decode("TRAINING_PAYLOAD payloads/b85e451afb52cc30.b64.txt"))
out = run("bash ~/stage4/diag.sh")
print(out[-2500:], flush=True)
print("=== caller.txt ===", flush=True)
print(run("cat ~/stage4/caller.txt")[:7500], flush=True)
print("DONE_STAGE4_JOBA", flush=True)
