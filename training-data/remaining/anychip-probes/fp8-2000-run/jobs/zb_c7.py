import base64, io, os, subprocess, tarfile
DEST = os.path.expanduser("~/fp8-2000-run-zb")
raw = base64.b64decode("""TRAINING_PAYLOAD payloads/1fbf9677a245dab9.b64.txt""")
tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz").extractall(DEST)
d = os.path.join(DEST, "c7_igpu")
p = subprocess.run(["bash", "-c", "glslangValidator -V igpu_fp16_gemm.comp -o igpu_fp16_gemm.spv && gcc -O2 -o igpu_host igpu_host.c -lvulkan -lm && ./igpu_host 0 64"],
                   cwd=d, capture_output=True, text=True, timeout=300)
print("rc:", p.returncode, flush=True)
print(p.stdout[-1500:], flush=True)
print(p.stderr[-800:], flush=True)
print("zb-c7 end", flush=True)
