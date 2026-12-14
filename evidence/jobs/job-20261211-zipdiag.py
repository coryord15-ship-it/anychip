import subprocess
out = subprocess.run(["bash","-c","cd /tmp && rm -rf zipx && mkdir zipx && cd zipx && unzip -o -q ~/tools/rocm-doctor/doctor-20261211.zip && ls -la; echo ---; python3 -c \"import json,glob; [print(f, json.load(open(f))['clocks']) for f in glob.glob('*.json')]\" 2>&1 | head -4"], capture_output=True, text=True)
print((out.stdout+out.stderr)[-1100:], flush=True)
print("DONE_ZIPDIAG", flush=True)
