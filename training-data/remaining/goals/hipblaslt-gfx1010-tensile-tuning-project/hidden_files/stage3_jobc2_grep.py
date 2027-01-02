import subprocess
def run(cmd, timeout=300):
    r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=timeout)
    return (r.stdout + r.stderr)
print(run("grep -n 'PT DataType' ~/stage3/jobc_sizes.txt"), flush=True)
print(run("awk '/===== HSS/,0' ~/stage3/jobc_sizes.txt | head -n 30"), flush=True)
print(run("grep -n 'sol\\[0\\]' ~/stage3/jobc_sizes.txt | head"), flush=True)
print("DONE_STAGE3_JOBC2", flush=True)
