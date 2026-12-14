import subprocess
p = subprocess.run(["bash", "-lc", "gzip -c ~/stage10-work/hp2-excerpt-p.txt | base64 -w0"], capture_output=True, text=True, timeout=60)
print("GZ64-P-BEGIN", flush=True)
print(p.stdout.strip(), flush=True)
print("GZ64-P-END", flush=True)
